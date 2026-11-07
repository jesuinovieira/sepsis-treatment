"""Hourly dose signals: what was given each stay-hour.

Rows align one-to-one with the trajectory rows of the observations grid. Per hour:

* ``vaso_dose``: the maximum norepinephrine-equivalent rate (mcg/kg/min) of any
  interval in mimic-code's ``norepinephrine_equivalent_dose`` overlapping the hour;
  0 when none.
* ``vaso_<agent>`` for each agent in ``doses.vasoactive_agents``: the maximum rate of
  that agent overlapping the hour, from mimic-code's ``vasoactive_agent``, in its own
  unit; 0 when none.
* ``antibiotic_active`` (``doses.antibiotic_flag``): 1 when an antibiotic order in
  mimic-code's ``antibiotic`` overlaps the hour.
* one column per fluid signal in ``doses.fluids.signals``: millilitres from
  ``inputevents`` with that ``ordercategoryname``, minus the excluded items. A record's
  amount is spread over the hours it overlaps in proportion to the overlap, so a
  one-minute bolus lands in one hour and an infusion over six hours is split.

Which signals compose an action, and how they are binned, is a variant choice
(``variant.py``), so every signal is extracted and stored separately. Rationale:
``docs/data_choices.md`` C.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from sepsis_mpc import paths
from sepsis_mpc.data import build_db, observations, schema

DOSES_FILE = "doses.parquet"
ANTIBIOTIC_COLUMN = "antibiotic_active"
_SIGNAL_NAME = re.compile(r"[a-z][a-z0-9_]*")


def vasoactive_columns(cfg: dict[str, Any]) -> list[str]:
    return [f"vaso_{a}" for a in cfg["doses"].get("vasoactive_agents", [])]


def signal_columns(cfg: dict[str, Any]) -> list[str]:
    """Dose columns in the hourly file, in file order."""
    dc = cfg["doses"]
    cols = [schema.VASO_RAW] + vasoactive_columns(cfg) + list(dc["fluids"]["signals"])
    if dc.get("antibiotic_flag", False):
        cols.append(ANTIBIOTIC_COLUMN)
    return cols


def _overlap(table: str, exprs: str) -> str:
    """Aggregate ``exprs`` over the rows of an interval table overlapping each grid hour."""
    return f"""
        SELECT g.stay_id, g.hour, {exprs}
        FROM grid g
        JOIN mimiciv_derived.{table} t
          ON t.stay_id = g.stay_id
         AND t.starttime < g.hour_start + INTERVAL '1' HOUR AND t.endtime > g.hour_start
        GROUP BY g.stay_id, g.hour
    """


def _vaso(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(_overlap("norepinephrine_equivalent_dose",
                                f"max(t.norepinephrine_equivalent_dose) AS {schema.VASO_RAW}")).df()


def _vasoactive(con: duckdb.DuckDBPyConnection, agents: list[str]) -> pd.DataFrame:
    bad = [a for a in agents if not _SIGNAL_NAME.fullmatch(a)]
    if bad:
        raise ValueError(f"vasoactive agent names must be snake_case identifiers: {bad}")
    exprs = ", ".join(f"max(t.{a}) AS vaso_{a}" for a in agents)
    return con.execute(_overlap("vasoactive_agent", exprs)).df()


def _antibiotic(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(f"""
        SELECT g.stay_id, g.hour, 1 AS {ANTIBIOTIC_COLUMN}
        FROM grid g
        JOIN mimiciv_derived.antibiotic t
          ON t.stay_id = g.stay_id
         AND t.starttime < g.hour_start + INTERVAL '1' HOUR AND t.stoptime > g.hour_start
        GROUP BY g.stay_id, g.hour
    """).df()


def _fluids(con: duckdb.DuckDBPyConnection, fcfg: dict[str, Any]) -> pd.DataFrame:
    signals: dict[str, str] = dict(fcfg["signals"])
    bad = [n for n in signals if not _SIGNAL_NAME.fullmatch(n)]
    if bad:
        raise ValueError(f"fluid signal names must be snake_case identifiers: {bad}")
    exclude = [int(i) for i in fcfg.get("exclude_items", [])] or [-1]
    con.register("fluid_categories", pd.DataFrame({"ordercategoryname": list(signals.values())}))
    con.register("fluid_excluded", pd.DataFrame({"itemid": exclude}))
    share = ("i.amount * epoch(least(i.endtime, g.hour_start + INTERVAL '1' HOUR) - greatest(i.starttime, g.hour_start))"
             " / greatest(epoch(i.endtime - i.starttime), 1)")
    cols = ", ".join(f"sum(CASE WHEN i.ordercategoryname = '{cat.replace(chr(39), chr(39) * 2)}' THEN {share} END) AS {name}"
                     for name, cat in signals.items())
    return con.execute(f"""
        SELECT g.stay_id, g.hour, {cols}
        FROM grid g
        JOIN mimiciv_icu.inputevents i
          ON i.stay_id = g.stay_id
         AND i.starttime < g.hour_start + INTERVAL '1' HOUR AND i.endtime > g.hour_start
        WHERE i.amountuom = 'ml' AND i.amount > 0
          AND i.ordercategoryname IN (SELECT ordercategoryname FROM fluid_categories)
          AND i.itemid NOT IN (SELECT itemid FROM fluid_excluded)
        GROUP BY g.stay_id, g.hour
    """).df()


def build_doses(mode: paths.Mode, obs: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Hourly dose signals for the trajectory rows of ``obs``, in the same order."""
    dc = cfg["doses"]
    grid = obs.loc[obs[observations.IN_TRAJECTORY], observations.KEY_COLUMNS].reset_index(drop=True)
    con = duckdb.connect(str(build_db.db_path(mode)), read_only=True)
    try:
        con.register("grid", grid)
        pieces = [_vaso(con)]
        agents = list(dc.get("vasoactive_agents", []))
        if agents:
            pieces.append(_vasoactive(con, agents))
        pieces.append(_fluids(con, dc["fluids"]))
        if dc.get("antibiotic_flag", False):
            pieces.append(_antibiotic(con))
    finally:
        con.close()
    df = grid
    for piece in pieces:
        df = df.merge(piece, on=["stay_id", "hour"], how="left")
    cols = signal_columns(cfg)
    df[cols] = df[cols].fillna(0.0).astype(float)
    return df[observations.KEY_COLUMNS + cols]


def write_doses(mode: paths.Mode, df: pd.DataFrame) -> Path:
    out = paths.processed_dir(mode) / DOSES_FILE
    df.to_parquet(out, index=False)
    return out


def read_doses(mode: paths.Mode) -> pd.DataFrame:
    return pd.read_parquet(paths.processed_dir(mode) / DOSES_FILE)
