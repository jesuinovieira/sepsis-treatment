"""Simulation loop, charting process, and controllers.

The loop advances all patients in 5-minute ticks. At each tick it

1. charts a blood pressure for the patients who are due (hourly, more often for some
   patients, sometimes rechecked after 15 minutes when the last reading was low) and returns lactate results that
   were ordered 30 minutes ago;
2. asks the controller for the fluid and vasopressor rates to hold over the tick;
3. integrates the patient model.

The charting process is the same under every controller, so the times of the
measurements carry information about the patient whatever policy is running. Its
noise is drawn up front, per patient and tick, from its own random stream: the same
patient gets the same reading errors under every policy (common random numbers), so
differences between policies are paired.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Protocol, Self

import jax.numpy as jnp
import numpy as np

from . import model
from .binning import features_at
from .model import BOLUS_TICKS, BOLUS_VOLUME, TICK

# Charting
MAP_NOISE = 3.0  # mmHg, measurement noise
LACT_NOISE = 0.2  # mmol/L
LACT_DELAY = 6  # ticks between ordering a lactate and seeing the result
# MIMIC-IV septic shock: after a MAP below 65 the next one comes within 15 minutes about
# a third of the time, else at the next hourly reading; lactate is repeated about every
# 3 h while above 2 mmol/L and every 5 to 6 h otherwise
RECHECK_LOW = 0.35  # chance a low pressure is rechecked after 15 minutes
# Some patients are charted much more often (MIMIC: 55 MAP readings in 48 h at the median,
# 83 at the 90th percentile; a quarter of the gaps after a normal reading are 20 min or
# less). Each patient's chance of a 30-min gap after a normal reading is U(0, 1) squared.
DENSE_GAP = 6  # ticks
LACT_EVERY, LACT_EVERY_HIGH, LACT_EVERY_LOW_MAP = 72, 36, 24  # ticks between orders

# Treatment
# Vasopressor titration, grounded on MIMIC-IV septic shock: rates near 0.15 at the
# start, median MAP 71.5 while on it
VASO_STEP = 0.05  # change of the vasopressor rate per clinician decision
VASO_START = 0.1  # first rate when starting
WEAN_MARGIN = 5.0  # mmHg above target before weaning
VASO_MAX = 1.0

type Rates = tuple[np.ndarray, np.ndarray]  # (fluid_rate, vaso_rate), (n,) each
type Dose = tuple[np.ndarray, np.ndarray]  # (fluid_l to give now, vaso_rate to hold)
type Policy = Callable[[np.ndarray], Dose]  # features (n, d) -> dose for the window


@dataclass
class Log:
    """What the chart contains, on the 5-minute tick grid. NaN means "not charted".

    map_obs, lact_obs : (n, ticks + 1) measurements; column j is a reading at
        time j * TICK
    fluid_rate, vaso_rate : (n, ticks) rates held during tick j, i.e. over
        [j, j + 1) * TICK
    damage : (n, ticks + 1) true accumulated damage. A real chart does not have
        this column.
    map_true : (n, ticks + 1) true pressure, for plotting only.
    final_damage : (n,) true damage at the end of the follow-up, which sets
        mortality: the outcome, read after the chart ends.
    act_prob : (n, ticks) probability the controller gave to the action it took at
        tick j, for off-policy estimates; NaN where it took no decision or does not
        report one. Only the scripted clinician reports it.
    """

    map_obs: np.ndarray
    lact_obs: np.ndarray
    fluid_rate: np.ndarray
    vaso_rate: np.ndarray
    damage: np.ndarray
    map_true: np.ndarray
    final_damage: np.ndarray
    act_prob: np.ndarray | None = None

    @property
    def n(self) -> int:
        """Number of patients."""
        return self.map_obs.shape[0]

    @property
    def ticks(self) -> int:
        """Number of 5-minute ticks, i.e. of actions, per patient."""
        return self.fluid_rate.shape[1]

    def save(self, path: Path, **extra: np.ndarray) -> None:
        """Write the chart, and any `extra` arrays (e.g. the patients), to a .npz file."""
        arrays = {f.name: getattr(self, f.name) for f in fields(self)}
        arrays = {k: v for k, v in arrays.items() if v is not None}
        np.savez_compressed(path, **arrays, **extra)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a chart written by `save`; extra arrays are ignored."""
        with np.load(path) as f:
            return cls(**{fl.name: f[fl.name] for fl in fields(cls) if fl.name in f})

    def events(self, patient: int) -> list[tuple[float, str, float]]:
        """One patient's chart as a list of (hours, kind, value) rows, as a real
        chart would store it: measurements, and each change of an infusion rate."""
        rows = []
        for j in range(self.ticks + 1):
            t = j * TICK
            if not np.isnan(self.map_obs[patient, j]):
                rows.append((t, "map", float(self.map_obs[patient, j])))
            if not np.isnan(self.lact_obs[patient, j]):
                rows.append((t, "lactate", float(self.lact_obs[patient, j])))
            if j < self.ticks:
                for kind, arr in (
                    ("fluid_rate", self.fluid_rate),
                    ("vaso_rate", self.vaso_rate),
                ):
                    prev = arr[patient, j - 1] if j > 0 else 0.0
                    if arr[patient, j] != prev:
                        rows.append((t, kind, float(arr[patient, j])))
        return rows


class Controller(Protocol):
    """What `simulate` needs from a controller."""

    def reset(self, n: int, rng: np.random.Generator) -> None:
        """Called once before the first tick."""
        ...

    def act(self, tick: int, log: Log, charted: np.ndarray) -> Rates:
        """Rates to hold over this tick, given the chart so far and a mask of the
        patients charted at this tick."""
        ...


def simulate(
    patients: model.Patients,
    controller: Controller,
    hours: float = 48.0,
    seed: int = 0,
    follow_up: float = 120.0,
) -> Log:
    """Run every patient for `hours` under `controller` and return the chart.

    `patients` comes from `model.sample_patients`. `seed` drives two separate random
    streams: the charting noise (drawn up front, so the same under every controller)
    and the controller's own randomness. Then a follow-up of `follow_up` hours with
    no new treatment (running infusions stop) and nothing charted, so the damage that
    treatment leaves behind (edema) counts in `final_damage`.
    """
    chart_seed, controller_seed = np.random.SeedSequence(seed).spawn(2)
    theta = {k: jnp.asarray(v) for k, v in patients["theta"].items()}
    x = jnp.asarray(patients["x0"])
    n, ticks = x.shape[0], int(round(hours / TICK))

    # Charting noise for every patient and tick, whatever the controller does
    chart_rng = np.random.default_rng(chart_seed)
    map_noise = MAP_NOISE * chart_rng.standard_normal((n, ticks + 1))
    gap_jitter = chart_rng.integers(-1, 2, (n, ticks + 1))
    lact_noise = LACT_NOISE * chart_rng.standard_normal((n, ticks + 1))
    recheck = chart_rng.random((n, ticks + 1)) < RECHECK_LOW
    dense = chart_rng.random(n) ** 2  # per patient: chance of a 30-min gap
    sooner = chart_rng.random((n, ticks + 1)) < dense[:, None]
    # Empty chart: no readings yet (NaN), zero rates
    log = Log(
        *(np.full((n, ticks + 1), np.nan, np.float32) for _ in range(2)),
        *(np.zeros((n, ticks), np.float32) for _ in range(2)),
        np.zeros((n, ticks + 1), np.float32),
        np.zeros((n, ticks + 1), np.float32),
        np.zeros(n, np.float32),
        np.full((n, ticks), np.nan, np.float32),
    )
    assert log.act_prob is not None

    # Charting state, per patient
    next_chart = np.zeros(n, int)  # everyone is charted on admission
    last_lact_order = np.full(n, -(10**6))
    lact_due = np.full(n, -1)  # tick the pending lactate result comes back
    lact_value = np.zeros(n, np.float32)
    lact_known = np.zeros(n, np.float32)  # last lactate result on the chart
    controller.reset(n, np.random.default_rng(controller_seed))

    for tick in range(ticks + 1):
        # The truth, kept in the log but not shown to the controller
        xn = np.asarray(x)
        map_true = np.asarray(model.batched_map(x, theta))
        log.map_true[:, tick], log.damage[:, tick] = map_true, xn[:, 5]

        # Charting: readings come hourly, or after 30 minutes for patients charted more
        # often; a low one is sometimes rechecked after 15 minutes. (3, 6 or 12 ticks,
        # give or take one)
        charted = next_chart == tick
        m = map_true + map_noise[:, tick]
        log.map_obs[charted, tick] = m[charted]
        gap = np.where((m >= 65.0) & sooner[:, tick], DENSE_GAP, 12)
        gap = np.where((m < 65.0) & recheck[:, tick], 3, gap) + gap_jitter[:, tick]
        next_chart = np.where(charted, tick + np.maximum(gap, 1), next_chart)

        # Lactate: ordered every 6 hours, every 3 hours while the last result was above
        # 2 mmol/L, or after 2 hours if the pressure is low. The value is drawn when
        # ordered and charted LACT_DELAY ticks later.
        since = tick - last_lact_order
        order = charted & (
            (since >= LACT_EVERY)
            | ((lact_known > 2.0) & (since >= LACT_EVERY_HIGH))
            | ((m < 65.0) & (since >= LACT_EVERY_LOW_MAP))
        )
        last_lact_order[order] = tick
        lact_due[order] = tick + LACT_DELAY
        lact_value[order] = xn[order, 4] + lact_noise[order, tick]
        back = lact_due == tick
        log.lact_obs[back, tick] = lact_value[back]
        lact_known[back] = lact_value[back]
        if tick == 0:  # admission lactate is available at once
            log.lact_obs[:, 0] = lact_value
            lact_known[:] = lact_value
            lact_due[:] = -1

        # The last column is the final state; no action is taken from it
        if tick == ticks:
            break

        # Act on the chart so far, then integrate the patients over the tick
        fluid, vaso = controller.act(tick, log, charted)
        log.fluid_rate[:, tick], log.vaso_rate[:, tick] = fluid, vaso
        prob = getattr(controller, "act_prob", None)
        if prob is not None:
            log.act_prob[:, tick] = prob
        u = jnp.stack([jnp.asarray(fluid), jnp.asarray(vaso)], axis=1)
        x = model.batched_step(x, u, tick * TICK, theta)

    # Follow-up: the patients evolve untreated until the outcome is read
    u = jnp.zeros((n, 2), jnp.float32)
    for j in range(int(round(follow_up / TICK))):
        x = model.batched_step(x, u, (ticks + j) * TICK, theta)
    log.final_damage[:] = np.asarray(x)[:, 5]
    return log


class NoTreatment:
    """Gives neither fluid nor vasopressor."""

    def reset(self, n: int, rng: np.random.Generator) -> None:
        self.n = n

    def act(self, tick: int, log: Log, charted: np.ndarray) -> Rates:
        return np.zeros(self.n, np.float32), np.zeros(self.n, np.float32)


class Clinician:
    """A scripted bedside protocol. It acts only when a pressure has just been charted.

    Below its pressure target it gives a 500 mL bolus if the last bolus raised the
    pressure and it has not reached its bolus limit for the last three hours;
    otherwise it raises the vasopressor, starting at VASO_START. WEAN_MARGIN mmHg above
    the target it weans the vasopressor. Practice varies from one patient's clinician
    to the next: the target (60 to 70 mmHg), the bolus limit (1 to 4) and how promptly
    they react are drawn per patient. With probability `eps` the clinician takes a
    random action instead. Both sources of variety are what lets a learner compare
    treatments.

    After each tick, `act_prob` holds the probability of the action it took at each
    charted patient (NaN elsewhere): the behavior policy that importance-sampling
    estimates need, exact rather than estimated. An action is a bolus or not and the
    new vasopressor rate.
    """

    def __init__(self, eps: float = 0.2) -> None:
        self.eps = eps

    def reset(self, n: int, rng: np.random.Generator) -> None:
        self.n, self.rng = n, rng

        # Each patient's clinician
        self.target = rng.uniform(60.0, 70.0, n)
        self.bolus_limit = rng.integers(1, 5, n)
        self.prompt = rng.uniform(0.5, 1.0, n)  # chance of reacting at a given reading

        # Treatment so far
        self.vaso = np.zeros(n, np.float32)
        self.bolus_left = np.zeros(n, int)  # ticks left of the running bolus
        self.bolus_starts: list[list[int]] = [[] for _ in range(n)]
        self.pre_bolus_map = np.full(n, np.nan)
        self.awaiting = np.zeros(n, bool)  # waiting to see the response to a bolus
        self.last_response = np.full(n, np.inf)  # no bolus yet counts as "responsive"

    def act(self, tick: int, log: Log, charted: np.ndarray) -> Rates:
        m = log.map_obs[:, tick]
        self.act_prob = np.full(self.n, np.nan, np.float32)
        for i in np.flatnonzero(charted):
            # Read the response to the last bolus at the first chart after it ended.
            if self.awaiting[i] and self.bolus_left[i] == 0:
                self.last_response[i] = m[i] - self.pre_bolus_map[i]
                self.awaiting[i] = False

            # Boluses started in the last 3 hours (36 ticks)
            recent = sum(1 for s in self.bolus_starts[i] if tick - s < 36)
            can_bolus = bool(self.bolus_left[i] == 0)
            responsive = can_bolus and self.last_response[i] >= 3.0
            fluid_ok = responsive and recent < self.bolus_limit[i]
            dist = self._action_dist(int(i), float(m[i]), can_bolus, fluid_ok)
            bolus, dv = False, 0.0

            # Below target: a bolus if fluid still helps, else more vasopressor;
            # far below, more vasopressor as well. Well above: wean, half the time.
            if m[i] < self.target[i] and self.rng.random() < self.prompt[i]:
                if fluid_ok:
                    bolus = True
                else:
                    dv += VASO_STEP
                if m[i] < self.target[i] - 10.0:
                    dv += VASO_STEP
                if self.vaso[i] == 0 and dv > 0:  # start at a useful rate
                    dv += VASO_START - VASO_STEP
            elif (
                m[i] > self.target[i] + WEAN_MARGIN
                and self.vaso[i] > 0
                and self.rng.random() < 0.5
            ):
                dv -= VASO_STEP

            # Random action instead: nothing, a bolus, vasopressor up or down
            if self.rng.random() < self.eps:
                choice = self.rng.integers(4)
                bolus = choice == 1 and can_bolus
                dv = {2: VASO_STEP, 3: -VASO_STEP}.get(int(choice), 0.0)

            if bolus:
                self.bolus_left[i] = BOLUS_TICKS
                self.bolus_starts[i].append(tick)
                self.pre_bolus_map[i] = m[i]
                self.awaiting[i] = True
            # Stay on the VASO_STEP grid: float32 sums drift (1e-8 left after weaning)
            steps = self._vaso_steps(self.vaso[i], dv)
            self.act_prob[i] = dist[(bool(bolus), steps)]
            self.vaso[i] = steps * VASO_STEP

        # A running bolus delivers BOLUS_VOLUME evenly over BOLUS_TICKS ticks
        fluid = np.where(self.bolus_left > 0, BOLUS_VOLUME / (BOLUS_TICKS * TICK), 0.0)
        self.bolus_left = np.maximum(self.bolus_left - 1, 0)
        return fluid.astype(np.float32), self.vaso.copy()

    def _action_dist(
        self, i: int, m: float, can_bolus: bool, fluid_ok: bool
    ) -> dict[tuple[bool, int], float]:
        """Probability of each action at a charted patient, before drawing one.

        Mirrors `act`: (bolus, new vasopressor rate in VASO_STEP units) -> probability.
        """
        dist: dict[tuple[bool, int], float] = {}

        def add(bolus: bool, dv: float, p: float) -> None:
            key = (bolus, self._vaso_steps(self.vaso[i], dv))
            dist[key] = dist.get(key, 0.0) + p

        # The protocol, taken with probability 1 - eps
        far = VASO_STEP if m < self.target[i] - 10.0 else 0.0
        keep = 1.0 - self.eps

        def start(dv: float) -> float:  # starting at VASO_START, as in `act`
            return dv + VASO_START - VASO_STEP if self.vaso[i] == 0 and dv > 0 else dv

        if m < self.target[i]:
            p = self.prompt[i]
            if fluid_ok:
                add(True, start(far), keep * p)
            else:
                add(False, start(VASO_STEP + far), keep * p)
            add(False, 0.0, keep * (1.0 - p))
        elif m > self.target[i] + WEAN_MARGIN and self.vaso[i] > 0:
            add(False, -VASO_STEP, keep * 0.5)
            add(False, 0.0, keep * 0.5)
        else:
            add(False, 0.0, keep)

        # A random action instead: nothing, a bolus (if none is running), up or down
        for bolus, dv in (
            (False, 0.0),
            (can_bolus, 0.0),
            (False, VASO_STEP),
            (False, -VASO_STEP),
        ):
            add(bolus, dv, self.eps / 4)
        return dist

    @staticmethod
    def _vaso_steps(vaso: float, dv: float) -> int:
        """New vasopressor rate after a change of `dv`, in whole VASO_STEPs within limits."""
        steps = int(np.round((vaso + dv) / VASO_STEP))
        return int(np.clip(steps, 0, round(VASO_MAX / VASO_STEP)))


class GridPolicy:
    """Deploys a policy that decides every `window` ticks.

    `choose(features) -> (fluid_l, vaso_rate)` receives the features computed from
    what has been charted up to the decision time (see `binning.features_at`). The
    fluid is given at once as back-to-back boluses, as the clinician gives it; the
    vasopressor rate is held until the next decision.
    """

    def __init__(self, choose: Policy, window: int) -> None:
        self.choose, self.window = choose, window

    def reset(self, n: int, rng: np.random.Generator) -> None:
        self.bolus_left = np.zeros(n, int)  # ticks left of the chosen boluses
        self.vaso = np.zeros(n, np.float32)

    def act(self, tick: int, log: Log, charted: np.ndarray) -> Rates:
        if tick % self.window == 0:
            fluid_l, self.vaso = self.choose(features_at(log, tick, self.window))
            # Queued after any bolus still running: a bolus is never stopped
            boluses = np.round(fluid_l / BOLUS_VOLUME).astype(int)
            self.bolus_left = self.bolus_left + boluses * BOLUS_TICKS
        fluid = np.where(self.bolus_left > 0, BOLUS_VOLUME / (BOLUS_TICKS * TICK), 0.0)
        self.bolus_left = np.maximum(self.bolus_left - 1, 0)
        return fluid.astype(np.float32), self.vaso
