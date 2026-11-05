"""Rewards stage: 0 on every step, +1 / -1 on the last step of each trajectory.

The last step is the last row of a stay however the trajectory ended (death, ICU
discharge, or the 72 h window closing). The sign comes from the outcome column
named in the config (``tuples.outcome``), today ``died_in_hospital``. The window
closing is a time limit rather than an outcome but is treated as terminal, as in
the AI Clinician; see ``docs/data_choices.md`` D1 and D6.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sepsis_mpc.data import schema

OUTCOMES = {"died_in_hospital"}


def add_rewards(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """``df`` must hold one row per stay-step, sorted by stay and step, with the outcome column."""
    outcome = cfg["tuples"]["outcome"]
    if outcome not in OUTCOMES:
        raise ValueError(f"unsupported outcome {outcome!r}; implemented: {sorted(OUTCOMES)}")
    df = df.copy()
    last = df.groupby(schema.STAY_ID, sort=False).cumcount(ascending=False) == 0
    sign = np.where(df[outcome].astype(bool), -1.0, 1.0)
    df[schema.REWARD] = np.where(last, sign, 0.0).astype(np.float32)
    df[schema.DONE] = last.astype(np.int8)
    return df
