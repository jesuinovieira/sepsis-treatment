"""Hourly observations: one row per stay-hour with what was measured in that hour.

A view of the facts (``facts.py``): the readings file summarised on a one-hour grid over
the whole ICU stay. Hour ``h`` covers ``[onset + h, onset + h + 1)``, negative before
onset. Rows run from ``observations.lookback_hours`` before the first in-stay hour to the
last hour starting before ICU discharge. ``in_trajectory`` marks the in-stay rows; the
earlier ones exist so a carry-forward can seed its first rows. Variants do not read this
file; they summarise the facts on their own clock (``variant.py``). It is here to look at
and for the simulator, which works in hours.

Each config group (``observations.groups``) names its columns and the rule that turns
the hour's readings into one value: ``mean``, ``last`` (the value at the hour's latest
reading time, readings sharing that time averaged), ``min``, ``max``, ``sum``. A group
can also keep the hour's minimum of some columns as extra ``<column>_min`` columns.
Readings outside their plausible range were already dropped when the facts were built.
NaN means nothing valid was measured.

Nothing is carried forward here and there are no measured flags.
Weight is the one exception, filled across the stay because it is quasi-static.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from sepsis_mpc import paths
from sepsis_mpc.data import facts

OBSERVATIONS_FILE = "observations.parquet"
KEY_COLUMNS = ["subject_id", "stay_id", "hour", "hour_start"]
IN_TRAJECTORY = "in_trajectory"
# added by the variant stage; defined here so both sides agree
MEASURED_SUFFIX = "_measured"
MIN_SUFFIX = "_min"

RULES = {
    "mean": "avg(value)",
    "min": "min(value)",
    "max": "max(value)",
    "sum": "sum(value)",
    "last": "avg(value) FILTER (WHERE charttime = ct)",
}
SOFA_COLUMNS = facts.SOFA_COLUMNS
URINE_COLUMNS = [facts.URINE_COLUMN]
INTERVAL_COLUMNS = list(facts.VENT_SIGNALS) + [facts.WEIGHT_SIGNAL]
STATIC_COLUMNS = ["age", "female", "height", "charlson"]
BUILTIN_GROUPS = {
    "sofa": SOFA_COLUMNS,
    "urine_output": URINE_COLUMNS,
    "intervals": INTERVAL_COLUMNS,
    "static": STATIC_COLUMNS,
}
# SOFA rows are timed at the end of their hour, so they match the hour that ends there.
_RIGHT_CLOSED_GROUPS = {"sofa"}


def feature_groups(cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Observation columns by group, in file order: the config groups (with their
    ``_min`` extras), then ``sofa``, ``urine_output``, ``intervals`` and ``static``.
    A variant names the groups it carries forward; ``intervals`` and ``static`` are
    complete every hour and never carried."""
    groups: dict[str, list[str]] = {}
    for group, spec in cfg["observations"]["groups"].items():
        names = [name for name, _ in facts.columns(spec["columns"])]
        names += [c + MIN_SUFFIX for c in spec.get("minima", [])]
        groups[group] = names
    for group, cols in BUILTIN_GROUPS.items():
        groups[group] = list(cols)
    return groups


def hourly_grid(cohort: pd.DataFrame, lookback_hours: int) -> pd.DataFrame:
    """One row per stay-hour over the ICU stay, hour ``h`` covering ``[onset + h, onset + h + 1)``
    (negative before onset). Includes ``lookback_hours`` before the first in-stay hour so
    carry-forward can seed the first rows; ``in_trajectory`` marks the in-stay rows."""
    hour = pd.Timedelta(hours=1)
    h_first = np.ceil((cohort["icu_intime"] - cohort["onset_time"]) / hour).astype(int)
    h_last = (
        np.ceil((cohort["icu_outtime"] - cohort["onset_time"]) / hour).astype(int) - 1
    )
    frames = []
    for row, hf, hl in zip(
        cohort.itertuples(index=False), h_first, h_last, strict=True
    ):
        if hl < hf:
            continue
        hours = np.arange(hf - lookback_hours, hl + 1)
        frames.append(
            pd.DataFrame(
                {
                    "subject_id": row.subject_id,
                    "hadm_id": row.hadm_id,
                    "stay_id": row.stay_id,
                    "hour": hours,
                    "hour_start": row.onset_time + hours * hour,
                    IN_TRAJECTORY: hours >= hf,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _hourly_group(
    con: duckdb.DuckDBPyConnection,
    names: list[str],
    rule: str,
    minima: list[str],
    right_closed: bool,
) -> pd.DataFrame:
    """One hourly value per feature of a group, by its rule, plus ``_min`` extras; wide."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {sorted(RULES)}, got {rule!r}")
    bad = [c for c in minima if c not in names]
    if bad:
        raise ValueError(f"minima columns not in the group: {bad}")
    con.register("wanted", pd.DataFrame({"feature": names}))
    cond = (
        "x.charttime > g.hour_start AND x.charttime <= g.hour_start + INTERVAL '1' HOUR"
        if right_closed
        else "x.charttime >= g.hour_start AND x.charttime < g.hour_start + INTERVAL '1' HOUR"
    )
    long = con.execute(f"""
        WITH r AS (
            SELECT g.stay_id, g.hour, x.feature, x.charttime, x.value
            FROM grid g
            JOIN readings x ON x.stay_id = g.stay_id AND {cond}
            WHERE x.feature IN (SELECT feature FROM wanted)
        ), timed AS (
            SELECT *, max(charttime) OVER (PARTITION BY stay_id, hour, feature) AS ct FROM r
        )
        SELECT stay_id, hour, feature, {RULES[rule]} AS value, min(value) AS vmin
        FROM timed
        GROUP BY stay_id, hour, feature
    """).df()
    if long.empty:
        return pd.DataFrame(
            columns=["stay_id", "hour"] + names + [c + MIN_SUFFIX for c in minima]
        )
    wide = long.pivot(index=["stay_id", "hour"], columns="feature", values="value")
    for c in minima:
        wide[c + MIN_SUFFIX] = long[long["feature"] == c].set_index(
            ["stay_id", "hour"]
        )["vmin"]
    for c in names:
        if c not in wide.columns:
            wide[c] = np.nan
    return wide[names + [c + MIN_SUFFIX for c in minima]].reset_index()


def _hourly_intervals(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Ventilation flags and weight for hours overlapping an interval record."""
    exprs = ", ".join(
        f"max(CASE WHEN i.signal = '{s}' THEN i.value END) AS {s}"
        for s in INTERVAL_COLUMNS
    )
    con.register("wanted_signals", pd.DataFrame({"signal": INTERVAL_COLUMNS}))
    return con.execute(f"""
        SELECT g.stay_id, g.hour, {exprs}
        FROM grid g
        JOIN intervals i
          ON i.stay_id = g.stay_id
         AND i.starttime < g.hour_start + INTERVAL '1' HOUR AND i.endtime > g.hour_start
        WHERE i.signal IN (SELECT signal FROM wanted_signals)
        GROUP BY g.stay_id, g.hour
    """).df()


def _apply_ranges(
    df: pd.DataFrame, cols: list[str], ranges: dict[str, list[float]]
) -> pd.DataFrame:
    """Range check on hourly values for the built-in groups (readings were checked per row)."""
    for c in cols:
        if c in ranges and c in df.columns:
            lo, hi = ranges[c]
            df[c] = df[c].where(df[c].between(lo, hi))
    return df


def build_observations(
    cohort: pd.DataFrame,
    readings: pd.DataFrame,
    intervals: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Hourly observations for every cohort stay, lookback rows included, from the facts."""
    oc = cfg["observations"]
    ranges = {k: list(v) for k, v in (oc.get("plausible_ranges") or {}).items()}
    grid = hourly_grid(cohort, int(oc["lookback_hours"]))

    con = duckdb.connect()
    try:
        con.register("grid", grid)
        con.register("readings", readings)
        con.register("intervals", intervals)
        pieces = []
        for spec in oc["groups"].values():
            names = [name for name, _ in facts.columns(spec["columns"])]
            pieces.append(
                _hourly_group(
                    con, names, spec["rule"], list(spec.get("minima", [])), False
                )
            )
        pieces.append(_hourly_group(con, SOFA_COLUMNS, "max", [], True))
        pieces.append(_hourly_group(con, URINE_COLUMNS, "sum", [], False))
        pieces.append(_hourly_intervals(con))
    finally:
        con.close()

    df = grid.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    for piece in pieces:
        df = df.merge(piece, on=["stay_id", "hour"], how="left")
    df = _apply_ranges(df, URINE_COLUMNS + [facts.WEIGHT_SIGNAL], ranges)
    for s in facts.VENT_SIGNALS:
        df[s] = df[s].fillna(0).astype(np.int8)
    df["weight"] = df.groupby("stay_id", sort=False)["weight"].transform(
        lambda s: s.ffill().bfill()
    )

    static = cohort[["stay_id", "age", "gender", "height", "charlson"]].assign(
        female=lambda d: (d["gender"] == "F").astype(np.int8)
    )
    static["height"] = static["height"].astype(float)
    df = df.merge(
        _apply_ranges(static[["stay_id"] + STATIC_COLUMNS], ["height"], ranges),
        on="stay_id",
        how="left",
    )

    df = df.drop(columns=["hadm_id"]).reset_index(drop=True)
    ordered = [c for cols in feature_groups(cfg).values() for c in cols]
    missing = [c for c in ordered if c not in df.columns]
    assert not missing, f"observation columns not built: {missing}"
    return df[KEY_COLUMNS + [IN_TRAJECTORY] + ordered]


def write_observations(mode: paths.Mode, df: pd.DataFrame) -> Path:
    out = paths.processed_dir(mode) / OBSERVATIONS_FILE
    df.to_parquet(out, index=False)
    return out


def read_observations(mode: paths.Mode) -> pd.DataFrame:
    return pd.read_parquet(paths.processed_dir(mode) / OBSERVATIONS_FILE)
