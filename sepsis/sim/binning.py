"""Turning a chart into (state, action, reward, next state) rows on a fixed grid.

Two choices are made here, and they are the subject of the project:

* `window`, the bin size in ticks (48 ticks = 4 hours, the usual choice);
* `align`, which summary of the chart is paired with the action of a window.

With `align="before"`, the state of window k is what was known when the window
started. With `align="same"`, it is the summary of window k itself, so it contains
measurements taken after the treatment of that window began, and the treatment
totals themselves. `"same"` reproduces the usual AI Clinician style table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import numpy as np

from .model import BOLUS_TICKS, BOLUS_VOLUME, TICK

if TYPE_CHECKING:  # sim imports this module, so import it for type checking only
    from .sim import Dose, Log

# Columns of the state, in order (see `features_at`)
FEATURES = (
    "map_mean",
    "map_last",
    "lactate",
    "lactate_age_h",
    "fluid_total_l",
    "vaso_rate",
    "hours",
)
FLUID_EDGES = (0.0, BOLUS_VOLUME)  # litres started in the window: none, one bolus, more
VASO_EDGES = (0.0, 0.1, 0.25)  # largest rate in the window: none, low, medium, high
EDGE_TOL = 1e-6  # a dose this close above an edge is on it (float32 rounding)


def features_at(log: Log, tick: int, window: int) -> np.ndarray:
    """Summary of everything charted up to and including time `tick`.

    The mean pressure is taken over the readings in the last `window` ticks, or is
    the last reading if there were none. Shape (n, len(FEATURES)).
    """
    # Pressure
    lo = max(tick - window + 1, 0)
    recent = log.map_obs[:, lo : tick + 1]
    map_last, _ = _last_observed(log.map_obs, tick)
    count = (~np.isnan(recent)).sum(axis=1)
    map_mean = np.where(
        count > 0, np.nansum(recent, axis=1) / np.maximum(count, 1), map_last
    )

    # Lactate, treatment so far (fluid in L, the rate running), time since admission
    lact, age = _last_observed(log.lact_obs, tick)
    fluid_total = log.fluid_rate[:, :tick].sum(axis=1) * TICK
    vaso = log.vaso_rate[:, tick - 1] if tick > 0 else np.zeros(log.n)
    hours = np.full(log.n, tick * TICK)

    return np.stack(
        [
            map_mean,
            map_last,
            lact,
            np.minimum(age * TICK, 12.0),  # lactate age in hours, capped at 12
            fluid_total,
            vaso,
            hours,
        ],
        axis=1,
    ).astype(np.float32)


@dataclass
class ActionCoder:
    """Discretizes the treatment of a window into (fluid level, vasopressor level),
    and maps a level back to the median dose that level had in the logs.

    Fluid is the litres started in the window: a bolus counts whole where it starts,
    so a level means the same treatment at every bin size. Vasopressor is the
    largest rate in the window.
    """

    window: int
    fluid_rep: np.ndarray  # litres given for each fluid level
    vaso_rep: np.ndarray  # rate given for each vasopressor level
    counts: np.ndarray  # (n_fluid, n_vaso) how often each pair occurs

    @classmethod
    def fit(cls, log: Log, window: int) -> Self:
        """Learn each level's dose, and how often each pair occurs, from the logs."""
        f, v = cls.window_treatment(log, window)
        fl, va = cls.levels(f, v)
        nf, nv = len(FLUID_EDGES) + 1, len(VASO_EDGES) + 1
        f_rep = np.array(
            [np.median(f[fl == i]) if (fl == i).any() else 0.0 for i in range(nf)]
        )
        v_rep = np.array(
            [np.median(v[va == i]) if (va == i).any() else 0.0 for i in range(nv)]
        )
        counts = np.zeros((nf, nv), int)
        np.add.at(counts, (fl.ravel(), va.ravel()), 1)
        return cls(window, f_rep, v_rep, counts)

    @staticmethod
    def window_treatment(log: Log, window: int) -> tuple[np.ndarray, np.ndarray]:
        """Treatment per patient and whole window, each (n, k): litres of fluid
        started, largest vasopressor rate."""
        k = log.ticks // window
        starts = _bolus_starts(log.fluid_rate)[:, : k * window]
        v = log.vaso_rate[:, : k * window].reshape(log.n, k, window)
        return starts.reshape(log.n, k, window).sum(axis=2) * BOLUS_VOLUME, v.max(
            axis=2
        )

    @staticmethod
    def levels(
        fluid_l: np.ndarray, vaso_max: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Levels of a window's treatment, from the edges above."""
        fl = np.digitize(fluid_l, np.add(FLUID_EDGES, EDGE_TOL), right=True)
        va = np.digitize(vaso_max, np.add(VASO_EDGES, EDGE_TOL), right=True)
        return fl, va

    @property
    def n_actions(self) -> int:
        """Number of (fluid level, vasopressor level) pairs."""
        return self.counts.size

    def encode(self, fl: np.ndarray, va: np.ndarray) -> np.ndarray:
        """(fluid level, vasopressor level) -> action index."""
        return fl * self.counts.shape[1] + va

    def decode(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Action index -> (fluid level, vasopressor level)."""
        return a // self.counts.shape[1], a % self.counts.shape[1]

    def dose(self, a: np.ndarray) -> Dose:
        """Action index -> (litres of fluid to give now, vasopressor rate to hold)."""
        fl, va = self.decode(a)
        return self.fluid_rep[fl].astype(np.float32), self.vaso_rep[va].astype(
            np.float32
        )


def transitions(
    log: Log, window: int, align: str, coder: ActionCoder, reward_scale: float = 10.0
) -> dict[str, np.ndarray]:
    """Build the table a batch learner is trained on.

    Returns a dict of arrays with one row per patient and window:
    S, A, R, S2, done. The reward of a window is minus the true damage accumulated
    during it (times `reward_scale`); the last window also carries the follow-up's,
    so the rewards of a stay sum to minus the damage that sets mortality. A real
    chart has no such column; it is used here so that the comparison isolates the
    handling of time from reward design.
    """
    assert align in ("before", "same")
    k = log.ticks // window
    f, v = ActionCoder.window_treatment(log, window)
    actions = coder.encode(*ActionCoder.levels(f, v))
    # "same" reads every state one window later, at the end of its own window
    shift = 0 if align == "before" else window

    S, A, R, S2, done = [], [], [], [], []
    for j in range(k):
        start, end = j * window, (j + 1) * window
        S.append(features_at(log, min(start + shift, log.ticks), window))
        S2.append(features_at(log, min(end + shift, log.ticks), window))
        A.append(actions[:, j])
        d_end = log.final_damage if j == k - 1 else log.damage[:, end]
        R.append(-reward_scale * (d_end - log.damage[:, start]))
        done.append(np.full(log.n, j == k - 1))

    cat = np.concatenate
    return dict(
        S=cat(S), A=cat(A), R=cat(R).astype(np.float32), S2=cat(S2), done=cat(done)
    )


def _last_observed(obs: np.ndarray, upto: int) -> tuple[np.ndarray, np.ndarray]:
    """Last non-NaN value in columns [0, upto], and how many ticks ago it was charted.

    NaN if nothing was charted yet (then the age is upto + 1).
    """
    seen = ~np.isnan(obs[:, : upto + 1])
    idx = np.where(seen, np.arange(upto + 1), -1).max(axis=1)
    value = np.where(idx >= 0, obs[np.arange(obs.shape[0]), idx], np.nan)
    return value, upto - idx


def _bolus_starts(fluid_rate: np.ndarray) -> np.ndarray:
    """Ticks where a bolus starts, (n, ticks) booleans.

    Assumes all fluid comes as boluses of BOLUS_TICKS ticks, as in this simulator:
    back-to-back boluses form one run, with a new bolus every BOLUS_TICKS ticks.
    """
    on = fluid_rate > 0
    run = np.zeros(on.shape[0], int)  # ticks since the current run began
    starts = np.zeros_like(on)
    for j in range(on.shape[1]):
        run = np.where(on[:, j], run + 1, 0)
        starts[:, j] = on[:, j] & ((run - 1) % BOLUS_TICKS == 0)
    return starts
