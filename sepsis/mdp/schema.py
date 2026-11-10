"""Column names and dtypes of the tuple file. This is the contract between workstreams.

Workstreams 2 (baselines) and 3 (EHR2Path) read ``TUPLE_COLUMNS``; change this
file only with their agreement and log the change in ``docs/decisions.md``.
"""

from __future__ import annotations

# Identifiers
SUBJECT_ID = "subject_id"
STAY_ID = "stay_id"
# step start in hours since sepsis onset, negative before it; integer on whole-hour clocks
HOUR = "hour"
# length of the step in hours: constant on a fixed clock, varying on an event clock
DT_HOURS = "dt_hours"

# Action: 5x5 grid of (vasopressor bin, fluid bin) flattened to 0..24
ACTION = "action"
VASO_BIN = "vaso_bin"  # 0..4, norepinephrine-equivalent mcg/kg/min
FLUID_BIN = "fluid_bin"  # 0..4, IV fluid volume mL in the hour
VASO_RAW = "vaso_dose"  # continuous, kept for later work
FLUID_RAW = "fluid_volume"

# Reward and termination
REWARD = "reward"  # 0 per step, +1 / -1 at window end
DONE = "done"
DIED_IN_HOSPITAL = "died_in_hospital"

# Split assigned per subject_id. Values: "train" | "val" | "test".
SPLIT = "split"

N_ACTIONS = 25
N_VASO_BINS = 5
N_FLUID_BINS = 5
WINDOW_HOURS = 72
GAMMA = 0.99  # per hour; a step discounts by GAMMA ** dt_hours

# State feature columns are chosen by the variant stage at build time and stored as
# every column not listed here. Keep this list exhaustive for non-state columns.
NON_STATE_COLUMNS = frozenset(
    {
        SUBJECT_ID,
        STAY_ID,
        HOUR,
        DT_HOURS,
        ACTION,
        VASO_BIN,
        FLUID_BIN,
        VASO_RAW,
        FLUID_RAW,
        REWARD,
        DONE,
        DIED_IN_HOSPITAL,
        SPLIT,
    }
)


def state_columns(columns) -> list[str]:
    """Return the state feature columns from a tuple-file column list."""
    return [c for c in columns if c not in NON_STATE_COLUMNS]
