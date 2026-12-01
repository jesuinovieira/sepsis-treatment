"""Turning a chart into one row per clinician decision: the event clock.

The scripted clinician decides when a pressure is charted, and only then
(`sim.Clinician`). On the event clock a row is one such reading:

* the state is the chart at that moment: the window tables' features
  (`binning.features_at`) plus what the clinician reads off the chart and a window
  summary loses (`EXTRA`);
* the action is what started right then: a bolus or not, and the change of the
  vasopressor rate in steps. Given the rate running, which the state holds, that is
  the action `Log.act_prob` gives the probability of;
* the reward is minus the true damage until the next reading, the last row carrying
  the follow-up's, as in `binning.transitions`.

A stay has as many rows as readings (about 58 in 48 h), not a fixed number. A policy
trained on these rows is deployed the same way, asked at every reading
(`sepsis.policies.event`), so the policy and the clinician share a clock and a
vocabulary: what a window table cannot give (decision 2026-11-23, the Q2 ceiling).

`EventLevelCoder` is the same clock with the window tables' vasopressor coding (the
level of the rate, not its change): one cell of the ablation that separates the clock
from the action coding (`configs/sim/event_ablation.yaml`).

Nothing here changes the simulator: `model.py` and `sim.py` are frozen (sim-v1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import numpy as np

from . import binning
from .model import BOLUS_TICKS, TICK
from .sim import VASO_MAX, VASO_STEP

if TYPE_CHECKING:
    from .sim import Log

LOOKBACK = 48  # ticks of readings in the mean pressure: 4 h, the headline window
RECENT = 36  # ticks: the clinician limits the boluses started in the last 3 hours
GAP_CAP = 2.0  # hours; also the gap of the admission reading, which has none before
RESPONSE_CAP = 20.0  # mmHg; "no bolus yet" is charted as +cap, as the clinician
# treats a patient who has had no bolus as one who responds to fluid
EXTRA = (
    "gap_h",  # hours since the previous pressure reading
    "bolus_running",  # 1 while a bolus is being given: no other can start
    "boluses_3h",  # boluses started in the last 3 hours
    "last_response",  # mmHg the last finished bolus raised the pressure by
)
FEATURES = (*binning.FEATURES, *EXTRA)
DV = (-1, 0, 1, 2, 3)  # vasopressor changes in VASO_STEPs: wean, hold, up, start (2-3)
TOP = round(VASO_MAX / VASO_STEP)  # the largest vasopressor rate, in VASO_STEPs


class ChartTracker:
    """The `EXTRA` features, followed tick by tick from the chart alone.

    One instance serves both uses, so they cannot disagree: building the table from
    a finished chart, and deploying a policy while the chart is being written.
    """

    def __init__(self, n: int) -> None:
        self.run = np.zeros(n, int)  # ticks the current run of fluid has lasted
        self.last_start = np.full(n, -(10**6))  # tick the last bolus started
        self.starts: list[np.ndarray] = []  # per past tick, who started a bolus
        self.pre_map = np.full(n, np.nan)  # last reading when that bolus started
        self.awaiting = np.zeros(n, bool)  # its response has not been read yet
        self.response = np.full(n, RESPONSE_CAP)
        self.last_reading = np.full(n, -(10**6))  # tick of the last reading
        self.map_last = np.full(n, np.nan)

    def update(self, tick: int, log: Log) -> np.ndarray:
        """The features at `tick`, (n, len(EXTRA)). Call once per tick, in order."""
        # The fluid of the tick that just ended is now on the chart
        if tick > 0:
            on = log.fluid_rate[:, tick - 1] > 0
            self.run = np.where(on, self.run + 1, 0)
            started = on & ((self.run - 1) % BOLUS_TICKS == 0)
            self.starts.append(started)
            self.last_start[started] = tick - 1
            self.pre_map[started] = self.map_last[started]
            self.awaiting[started] = True
        running = tick - self.last_start < BOLUS_TICKS

        # A reading: the first one after a bolus ends shows its response
        m = log.map_obs[:, tick]
        charted = ~np.isnan(m)
        read = charted & self.awaiting & ~running
        self.response[read] = m[read] - self.pre_map[read]
        self.awaiting[read] = False
        gap = np.minimum((tick - self.last_reading) * TICK, GAP_CAP)
        self.last_reading[charted] = tick
        self.map_last[charted] = m[charted]

        recent = np.sum(self.starts[-(RECENT - 1) :], axis=0) if self.starts else 0
        return np.column_stack(
            [
                gap,
                running,
                np.broadcast_to(recent, running.shape),
                np.clip(self.response, -RESPONSE_CAP, RESPONSE_CAP),
            ]
        ).astype(np.float32)


def features_at(log: Log, tick: int, tracker: ChartTracker) -> np.ndarray:
    """The event-clock state of every patient at `tick`, (n, len(FEATURES)).
    Advances `tracker`: call once per tick, in order."""
    extra = tracker.update(tick, log)
    return np.column_stack([binning.features_at(log, tick, LOOKBACK), extra])


@dataclass
class EventCoder:
    """Actions of the event clock: (bolus started or not, vasopressor change in
    steps), and how often each occurs in the logs it was fitted on."""

    counts: np.ndarray  # (2, len(DV))
    exact = True  # `Log.act_prob` is the probability of one of these actions

    @classmethod
    def fit(cls, log: Log) -> Self:
        """Count each action over the clinician's decisions in `log`."""
        decide = decisions(log)
        bolus, dv = actions(log)
        counts = np.zeros((2, len(DV)), int)
        np.add.at(counts, (bolus[decide], dv[decide]), 1)
        return cls(counts)

    def actions(self, log: Log) -> np.ndarray:
        """The action index of what started at each tick, (n, ticks)."""
        return self.encode(*actions(log))

    @property
    def n_actions(self) -> int:
        """Number of (bolus, vasopressor change) pairs."""
        return self.counts.size

    def encode(self, bolus: np.ndarray, dv: np.ndarray) -> np.ndarray:
        """(bolus 0/1, index of the change in DV) -> action index."""
        return bolus * len(DV) + dv

    def decode(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Action index -> (bolus 0/1, index of the change in DV)."""
        return a // len(DV), a % len(DV)

    def change(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Action index -> (start a bolus, vasopressor change in steps)."""
        bolus, dv = self.decode(np.asarray(a))
        return bolus.astype(bool), np.asarray(DV)[dv]

    def apply(self, a: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Action index, and the rate running in steps -> (start a bolus, the new
        rate in steps): the rate moves by the chosen change, within its limits."""
        bolus, dv = self.change(a)
        return bolus, np.clip(steps + dv, 0, TOP)


@dataclass
class EventLevelCoder:
    """Actions of the event clock with the vasopressor coded as on the window tables:
    (bolus started or not, level of the rate after the decision), the levels being
    those of `binning.VASO_EDGES` (none, low, medium, high).

    A level is deployed as its median rate in the logs, as `binning.ActionCoder`
    does: every decision sets the rate again, so holding a rate that is not a level's
    median cannot be said. Several changes can land in one level, so the clinician's
    exact probability of a decision (`Log.act_prob`) is not the probability of one of
    these actions.
    """

    counts: np.ndarray  # (2, levels)
    vaso_steps: np.ndarray  # the rate set for each level, in VASO_STEPs
    exact = False

    @classmethod
    def fit(cls, log: Log) -> Self:
        """Count each action over the clinician's decisions in `log`, and learn each
        level's rate."""
        decide = decisions(log)
        bolus = binning._bolus_starts(log.fluid_rate).astype(int)[decide]
        rate = log.vaso_rate[decide]
        level = cls.levels(rate)
        n = len(binning.VASO_EDGES) + 1
        counts = np.zeros((2, n), int)
        np.add.at(counts, (bolus, level), 1)
        rep = [
            np.median(rate[level == k]) if (level == k).any() else 0.0 for k in range(n)
        ]
        return cls(counts, np.rint(np.array(rep) / VASO_STEP).astype(int))

    @staticmethod
    def levels(rate: np.ndarray) -> np.ndarray:
        """Level of a vasopressor rate, from the window tables' edges."""
        edges = np.add(binning.VASO_EDGES, binning.EDGE_TOL)
        return np.digitize(rate, edges, right=True)

    @property
    def n_actions(self) -> int:
        """Number of (bolus, vasopressor level) pairs."""
        return self.counts.size

    def encode(self, bolus: np.ndarray, level: np.ndarray) -> np.ndarray:
        """(bolus 0/1, vasopressor level) -> action index."""
        return bolus * self.counts.shape[1] + level

    def decode(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Action index -> (bolus 0/1, vasopressor level)."""
        return a // self.counts.shape[1], a % self.counts.shape[1]

    def actions(self, log: Log) -> np.ndarray:
        """The action index of what started at each tick, (n, ticks)."""
        bolus = binning._bolus_starts(log.fluid_rate).astype(int)
        return self.encode(bolus, self.levels(log.vaso_rate))

    def apply(self, a: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Action index, and the rate running in steps -> (start a bolus, the new
        rate in steps): the chosen level's rate, whatever was running."""
        bolus, level = self.decode(np.asarray(a))
        return bolus.astype(bool), self.vaso_steps[level]


type Coder = EventCoder | EventLevelCoder


def decisions(log: Log) -> np.ndarray:
    """Where a decision was taken, (n, ticks) booleans: a pressure was charted. The
    last column of the chart is the final state; no action is taken from it."""
    return ~np.isnan(log.map_obs[:, : log.ticks])


def actions(log: Log) -> tuple[np.ndarray, np.ndarray]:
    """What started at each tick, (n, ticks) each: a bolus (0/1), and the index in DV
    of the vasopressor change from the tick before."""
    bolus = binning._bolus_starts(log.fluid_rate).astype(int)
    before = np.concatenate(
        [np.zeros((log.n, 1), log.vaso_rate.dtype), log.vaso_rate[:, :-1]], axis=1
    )
    steps = np.rint((log.vaso_rate - before) / VASO_STEP).astype(int)
    return bolus, np.clip(steps, DV[0], DV[-1]) - DV[0]


def transitions(
    log: Log, coder: Coder, reward_scale: float = 10.0
) -> dict[str, np.ndarray]:
    """The event-clock table: one row per patient and decision, a stay's rows together
    and in time order.

    S, A, R, S2, done as `binning.transitions`, plus `patient` and `tick` (whose
    decision, and when) and, when the log has it and the coding allows
    (`coder.exact`), `act_prob`: the exact probability the clinician gave the action
    it took. The next state of a stay's last decision is the chart at the end of the
    stay.
    """
    tracker = ChartTracker(log.n)
    states = np.stack(
        [features_at(log, j, tracker) for j in range(log.ticks + 1)], axis=1
    )  # (n, ticks + 1, features)
    patient, tick = np.nonzero(decisions(log))  # patient by patient, in time order
    last = np.append(patient[1:] != patient[:-1], True)
    nxt = np.where(last, log.ticks, np.append(tick[1:], 0))  # tick of the next state
    d_next = np.where(last, log.final_damage[patient], log.damage[patient, nxt])
    out = dict(
        S=states[patient, tick],
        A=coder.actions(log)[patient, tick],
        R=(-reward_scale * (d_next - log.damage[patient, tick])).astype(np.float32),
        S2=states[patient, nxt],
        done=last,
        patient=patient,
        tick=tick,
    )
    if coder.exact and log.act_prob is not None:
        out["act_prob"] = log.act_prob[patient, tick]
    return out
