"""Hourly dose signals: what was given each stay-hour.

Rows align one-to-one with the trajectory rows of the observations grid. Per hour:

* ``vaso_dose``: the maximum norepinephrine-equivalent rate (mcg/kg/min) of any
  interval in mimic-code's ``norepinephrine_equivalent_dose`` overlapping the hour;
  0 when none.
* one column per fluid signal in ``doses.fluids.signals``: millilitres from
  ``inputevents`` with that ``ordercategoryname``, minus the excluded items. A record's
  amount is spread over the hours it overlaps in proportion to the overlap, so a
  one-minute bolus lands in one hour and an infusion over six hours is split.

Which signals compose an action, and how they are binned, is a variant choice
(``variant.py``), so every category is extracted and stored separately. Rationale:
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
_SIGNAL_NAME = re.compile(r"[a-z][a-z0-9_]*")


def signal_columns(cfg: dict[str, Any]) -> list[str]:
    """Dose columns in the hourly file: the vasopressor rate then each fluid signal."""
    return [schema.VASO_RAW] + list(cfg["doses"]["fluids"]["signals"])


def _vaso(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(f"""
        SELECT g.stay_id, g.hour, max(v.norepinephrine_equivalent_dose) AS {schema.VASO_RAW}
        FROM grid g
        JOIN mimiciv_derived.norepinephrine_equivalent_dose v
          ON v.stay_id = g.stay_id
         AND v.starttime < g.hour_start + INTERVAL '1' HOUR AND v.endtime > g.hour_start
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
    grid = obs.loc[obs[observations.IN_TRAJECTORY], observations.KEY_COLUMNS].reset_index(drop=True)
    con = duckdb.connect(str(build_db.db_path(mode)), read_only=True)
    try:
        con.register("grid", grid)
        vaso = _vaso(con)
        fluids = _fluids(con, cfg["doses"]["fluids"])
    finally:
        con.close()
    df = grid.merge(vaso, on=["stay_id", "hour"], how="left").merge(fluids, on=["stay_id", "hour"], how="left")
    cols = signal_columns(cfg)
    df[cols] = df[cols].fillna(0.0).astype(float)
    return df


def write_doses(mode: paths.Mode, df: pd.DataFrame) -> Path:
    out = paths.processed_dir(mode) / DOSES_FILE
    df.to_parquet(out, index=False)
    return out


def read_doses(mode: paths.Mode) -> pd.DataFrame:
    return pd.read_parquet(paths.processed_dir(mode) / DOSES_FILE)
