"""Variant stage: one learning problem from the shared hourly files.

The hourly files hold facts: what was observed each hour (``states.parquet``) and what
was given each hour (``actions.parquet``). A variant (``configs/variants/<name>.yaml``)
decides how those become a decision problem:

* which observations are state features and how long a reading stays valid
  (``carry_forward``, ``select_features``);
* which dose signals compose each action (``compose_actions``);
* the decision step and how hours aggregate into it (``aggregate_steps``): the state
  from the step's first hour, its mean, or its last hour; a measured flag set when the
  feature was measured anywhere in the step; doses summed or maxed per component.

Bins, rewards, the split and imputation follow in ``tuples.py``. Everything here is
cheap, so variants are built on demand; the hourly files are built once per mode.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sepsis_mpc.data import schema, states
from sepsis_mpc.data.actions import DOSE_COLUMNS

STATE_AGGREGATES = ("first", "mean", "last")
DOSE_AGGREGATES = ("sum", "max", "mean")


def carry_forward(hourly: pd.DataFrame, groups: dict[str, list[str]], caps: dict[str, int | None],
                  flags: bool) -> pd.DataFrame:
    """Observations to beliefs. Each group named in ``caps`` is carried forward within a
    stay for at most that many hours (``None`` = no limit) and, when ``flags`` is set, gets
    a ``<feature>_measured`` column that is 1 when the hour had a reading of its own.
    Lookback rows seed the carry and are then dropped."""
    unknown = set(caps) - set(groups)
    if unknown:
        raise ValueError(f"carry_forward_hours names unknown groups: {sorted(unknown)}")
    df = hourly.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    ordered: list[str] = []
    for group, cols in groups.items():
        cols = [c for c in cols if c in df.columns]
        ordered += cols
        if group not in caps:
            continue
        if flags:
            for c in cols:
                df[c + states.MEASURED_SUFFIX] = df[c].notna().astype(np.int8)
            ordered += [c + states.MEASURED_SUFFIX for c in cols]
        limit = caps[group]
        df[cols] = df.groupby("stay_id", sort=False)[cols].ffill(limit=None if limit is None else int(limit))
    df = df[df[states.IN_TRAJECTORY]]
    return df[states.KEY_COLUMNS + ordered].reset_index(drop=True)


def select_features(df: pd.DataFrame, features: list[str] | None, flags: bool) -> pd.DataFrame:
    """Keep the listed features (and their flags when present). ``None`` keeps everything."""
    if features is None:
        return df
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"state.features not in the hourly file: {missing}")
    cols = list(features)
    if flags:
        cols += [f + states.MEASURED_SUFFIX for f in features if f + states.MEASURED_SUFFIX in df.columns]
    return df[states.KEY_COLUMNS + cols]


def compose_actions(hourly_actions: pd.DataFrame, acfg: dict[str, Any]) -> pd.DataFrame:
    """The variant's two continuous doses, each the sum of the hourly signals it names."""
    out = hourly_actions[states.KEY_COLUMNS].copy()
    for name, col in (("vaso", schema.VASO_RAW), ("fluid", schema.FLUID_RAW)):
        sources = list(acfg[name]["source"])
        missing = [s for s in sources if s not in hourly_actions.columns]
        if missing:
            raise ValueError(f"actions.{name}.source not in the hourly file: {missing}")
        out[col] = hourly_actions[sources].sum(axis=1).astype(float)
    return out


def aggregate_steps(st: pd.DataFrame, ac: pd.DataFrame, step_hours: int, state_rule: str,
                    dose_rules: dict[str, str]) -> pd.DataFrame:
    """One row per stay-step. ``state_rule`` picks the step's state (first | mean | last
    hour); flags are 1 when measured anywhere in the step; each dose follows its rule
    (sum | max | mean). Step 1 is the identity."""
    if state_rule not in STATE_AGGREGATES:
        raise ValueError(f"state.aggregate must be one of {STATE_AGGREGATES}, got {state_rule!r}")
    bad = {k: v for k, v in dose_rules.items() if v not in DOSE_AGGREGATES}
    if bad:
        raise ValueError(f"action aggregate must be one of {DOSE_AGGREGATES}, got {bad}")
    df = st.merge(ac[states.KEY_COLUMNS + DOSE_COLUMNS], on=states.KEY_COLUMNS, how="left")
    assert len(df) == len(st) and df[DOSE_COLUMNS].notna().all().all(), "actions must cover every state row"
    df = df.sort_values([schema.STAY_ID, schema.HOUR]).reset_index(drop=True)
    if step_hours == 1:
        return df.drop(columns=["hour_start"])

    df["_step"] = df[schema.HOUR] // step_hours
    keys = [schema.STAY_ID, "_step"]
    grp = df.groupby(keys, sort=True)
    state_cols = [c for c in st.columns if c not in states.KEY_COLUMNS]
    flag_cols = [c for c in state_cols if c.endswith(states.MEASURED_SUFFIX)]
    value_cols = [c for c in state_cols if c not in flag_cols]

    parts = [grp.head(1).set_index(keys)[[schema.SUBJECT_ID, schema.HOUR]]]
    if state_rule == "first":
        parts.append(grp.head(1).set_index(keys)[value_cols])
    elif state_rule == "last":
        parts.append(grp.tail(1).set_index(keys)[value_cols])
    else:
        parts.append(grp[value_cols].mean())
    if flag_cols:
        parts.append(grp[flag_cols].max())
    parts.append(grp.agg({schema.VASO_RAW: dose_rules["vaso"], schema.FLUID_RAW: dose_rules["fluid"]}))

    out = pd.concat(parts, axis=1).reset_index().drop(columns="_step")
    out = out[[schema.SUBJECT_ID, schema.STAY_ID, schema.HOUR] + state_cols + DOSE_COLUMNS]
    return out.sort_values([schema.STAY_ID, schema.HOUR]).reset_index(drop=True)
