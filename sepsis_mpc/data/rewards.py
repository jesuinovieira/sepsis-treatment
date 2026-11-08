"""Rewards stage: 0 on every step, +scale / -scale on the last step of each trajectory.

The last step is the last row of a stay however the trajectory ended (death, ICU
discharge, or the 72 h window closing); it is terminal, as in the AI Clinician
(``docs/decisions.md`` 2026-11-05, D8). The sign comes from the outcome column named
in the variant (``reward.outcome``), the magnitude from ``reward.scale`` (the paper
used 100). See ``docs/data_choices.md`` D1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sepsis_mpc.data import schema

OUTCOMES = {"died_in_hospital"}


def add_rewards(df: pd.DataFrame, rcfg: dict[str, Any]) -> pd.DataFrame:
    """``df`` must hold one row per stay-step, sorted by stay and step, with the outcome column."""
    outcome = rcfg["outcome"]
    if outcome not in OUTCOMES:
        raise ValueError(
            f"unsupported outcome {outcome!r}; implemented: {sorted(OUTCOMES)}"
        )
    scale = float(rcfg.get("scale", 1.0))
    df = df.copy()
    last = df.groupby(schema.STAY_ID, sort=False).cumcount(ascending=False) == 0
    sign = np.where(df[outcome].astype(bool), -scale, scale)
    df[schema.REWARD] = np.where(last, sign, 0.0).astype(np.float32)
    df[schema.DONE] = last.astype(np.int8)
    return df
