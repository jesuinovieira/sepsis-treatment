"""Hourly dose signals: what was given each stay-hour.

A view of the facts (``facts.py``): the intervals file summarised on the observations
grid, trajectory rows only. Per hour and signal:

* a ``rate`` signal (``vaso_dose``, the norepinephrine equivalent; ``vaso_<agent>`` for
  each agent in ``doses.vasoactive_agents``): the maximum rate of any segment
  overlapping the hour, 0 when none;
* an ``amount`` signal (one per fluid category in ``doses.fluids.signals``): the
  millilitres given in the hour, each record's amount spread over the hours it
  overlaps in proportion to the overlap, so a one-minute bolus lands in one hour and
  an infusion over six hours is split;
* a ``flag`` signal (``antibiotic_active``): 1 when an order overlaps the hour.

Which signals compose an action, and how they are binned, is a variant choice
(``variant.py``), so every signal is kept separately. Rationale: ``docs/data_choices.md`` C.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from sepsis_mpc import paths
from sepsis_mpc.data import facts, observations, schema

DOSES_FILE = "doses.parquet"
ANTIBIOTIC_COLUMN = facts.ANTIBIOTIC_SIGNAL


def vasoactive_columns(cfg: dict[str, Any]) -> list[str]:
    return [f"vaso_{a}" for a in cfg["doses"].get("vasoactive_agents", [])]


def signal_columns(cfg: dict[str, Any]) -> list[str]:
    """Dose columns in the hourly file, in file order."""
    dc = cfg["doses"]
    cols = [schema.VASO_RAW] + vasoactive_columns(cfg) + list(dc["fluids"]["signals"])
    if dc.get("antibiotic_flag", False):
        cols.append(ANTIBIOTIC_COLUMN)
    return cols


def build_doses(
    obs: pd.DataFrame, intervals: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Hourly dose signals for the trajectory rows of ``obs``, in the same order."""
    cols = signal_columns(cfg)
    grid = obs.loc[
        obs[observations.IN_TRAJECTORY], observations.KEY_COLUMNS
    ].reset_index(drop=True)
    con = duckdb.connect()
    try:
        con.register("grid", grid)
        con.register("intervals", intervals)
        con.register("wanted", pd.DataFrame({"signal": cols}))
        long = con.execute("""
            SELECT g.stay_id, g.hour, i.signal,
                   CASE WHEN i.kind = 'amount'
                        THEN sum(i.value * epoch(least(i.endtime, g.hour_start + INTERVAL '1' HOUR)
                                                 - greatest(i.starttime, g.hour_start))
                                 / greatest(epoch(i.endtime - i.starttime), 1))
                        ELSE max(i.value) END AS value
            FROM grid g
            JOIN intervals i
              ON i.stay_id = g.stay_id
             AND i.starttime < g.hour_start + INTERVAL '1' HOUR AND i.endtime > g.hour_start
            WHERE i.signal IN (SELECT signal FROM wanted)
            GROUP BY g.stay_id, g.hour, i.signal, i.kind
        """).df()
    finally:
        con.close()
    wide = long.pivot(
        index=["stay_id", "hour"], columns="signal", values="value"
    ).reset_index()
    df = grid.merge(wide, on=["stay_id", "hour"], how="left")
    for c in cols:
        if c not in df.columns:
            df[c] = 0.0
    df[cols] = df[cols].fillna(0.0).astype(float)
    return df[observations.KEY_COLUMNS + cols]


def write_doses(mode: paths.Mode, df: pd.DataFrame) -> Path:
    out = paths.processed_dir(mode) / DOSES_FILE
    df.to_parquet(out, index=False)
    return out


def read_doses(mode: paths.Mode) -> pd.DataFrame:
    return pd.read_parquet(paths.processed_dir(mode) / DOSES_FILE)
