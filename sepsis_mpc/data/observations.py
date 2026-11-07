"""Hourly observations: one row per stay-hour with what was measured in that hour.

For each cohort stay, hour ``h`` covers ``[window_start + h, window_start + h + 1)``.
Rows run from ``observations.lookback_hours`` before the trajectory start to the last hour
starting before ``min(window_end, icu_outtime)``. ``in_trajectory`` marks the rows that
belong to the trajectory; the earlier rows exist only so a variant's carry-forward can
seed its first rows. Hour numbering counts from ``window_start`` so ``h`` means the same
time since onset for every stay.

Per feature: readings inside the hour are averaged, NaN when there was none. Nothing is
carried forward here and there are no measured flags. How long a reading stays valid is a
modelling choice, so it lives in the variant stage (``variant.py``). Values stay in
clinical units. Weight is the one exception, filled across the stay because it is
quasi-static. Fluid balance is not here; it is derived from infusions in the doses stage.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from sepsis_mpc import paths
from sepsis_mpc.data import build_db

OBSERVATIONS_FILE = "observations.parquet"
KEY_COLUMNS = ["subject_id", "stay_id", "hour", "hour_start"]
IN_TRAJECTORY = "in_trajectory"
MEASURED_SUFFIX = "_measured"   # added by the variant stage; defined here so both sides agree

# Point-in-time sources: group -> (derived table, join key, extra WHERE clause).
# Features in each group are listed in the config under observations.features.<group>.
POINT_SOURCES: dict[str, tuple[str, str, str]] = {
    "vitals": ("vitalsign", "stay_id", ""),
    "gcs": ("gcs", "stay_id", ""),
    "chemistry": ("chemistry", "hadm_id", ""),
    "complete_blood_count": ("complete_blood_count", "hadm_id", ""),
    "coagulation": ("coagulation", "hadm_id", ""),
    "bg": ("bg", "hadm_id", "AND specimen = 'ART.'"),
    "enzyme": ("enzyme", "hadm_id", ""),
}
SOFA_COLUMNS = ["sofa_24hours", "respiration_24hours", "coagulation_24hours", "liver_24hours",
                "cardiovascular_24hours", "cns_24hours", "renal_24hours"]
INTERVAL_COLUMNS = ["vent_invasive", "weight"]
STATIC_COLUMNS = ["age", "female"]


def feature_groups(cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Observation columns by group, in file order. A variant names the groups it carries
    forward; ``intervals`` and ``static`` are complete every hour and never carried."""
    groups = {g: list(cols) for g, cols in cfg["observations"]["features"].items()}
    groups["sofa"] = list(SOFA_COLUMNS)
    groups["urine_output"] = ["urine_output"]
    groups["intervals"] = list(INTERVAL_COLUMNS)
    groups["static"] = list(STATIC_COLUMNS)
    return groups


def hourly_grid(cohort: pd.DataFrame, lookback_hours: int) -> pd.DataFrame:
    """One row per stay-hour. Includes ``lookback_hours`` before the trajectory start so
    carry-forward can seed the first rows; ``in_trajectory`` marks the rows to keep."""
    hour = pd.Timedelta(hours=1)
    end = cohort[["window_end", "icu_outtime"]].min(axis=1)
    h_first = np.ceil((cohort["trajectory_start"] - cohort["window_start"]) / hour).astype(int)
    h_last = np.ceil((end - cohort["window_start"]) / hour).astype(int) - 1
    frames = []
    for row, hf, hl in zip(cohort.itertuples(index=False), h_first, h_last):
        if hl < hf:
            continue
        hours = np.arange(max(hf - lookback_hours, -lookback_hours), hl + 1)
        frames.append(pd.DataFrame({
            "subject_id": row.subject_id, "hadm_id": row.hadm_id, "stay_id": row.stay_id,
            "hour": hours, "hour_start": row.window_start + hours * hour,
            IN_TRAJECTORY: hours >= hf,
        }))
    return pd.concat(frames, ignore_index=True)


def _hourly_means(con: duckdb.DuckDBPyConnection, table: str, key: str, where: str,
                  columns: list[str]) -> pd.DataFrame:
    aggs = ", ".join(f"avg({c}) AS {c}" for c in columns)
    return con.execute(f"""
        SELECT g.stay_id, g.hour, {aggs}
        FROM grid g
        JOIN mimiciv_derived.{table} t
          ON t.{key} = g.{key}
         AND t.charttime >= g.hour_start AND t.charttime < g.hour_start + INTERVAL '1' HOUR
        WHERE 1=1 {where}
        GROUP BY g.stay_id, g.hour
    """).df()


def _sofa(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    cols = ", ".join(f"max(s.{c}) AS {c}" for c in SOFA_COLUMNS)
    return con.execute(f"""
        SELECT g.stay_id, g.hour, {cols}
        FROM grid g
        JOIN mimiciv_derived.sofa s
          ON s.stay_id = g.stay_id
         AND s.endtime > g.hour_start AND s.endtime <= g.hour_start + INTERVAL '1' HOUR
        GROUP BY g.stay_id, g.hour
    """).df()


def _urine(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute("""
        SELECT g.stay_id, g.hour, sum(u.urineoutput) AS urine_output
        FROM grid g
        JOIN mimiciv_derived.urine_output u
          ON u.stay_id = g.stay_id
         AND u.charttime >= g.hour_start AND u.charttime < g.hour_start + INTERVAL '1' HOUR
        GROUP BY g.stay_id, g.hour
    """).df()


def _intervals(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Invasive ventilation flag and weight for hours overlapping an interval record."""
    return con.execute("""
        SELECT g.stay_id, g.hour,
               max(CASE WHEN v.ventilation_status = 'InvasiveVent' THEN 1 ELSE 0 END) AS vent_invasive,
               max(w.weight) AS weight
        FROM grid g
        LEFT JOIN mimiciv_derived.ventilation v
          ON v.stay_id = g.stay_id
         AND v.starttime < g.hour_start + INTERVAL '1' HOUR AND v.endtime > g.hour_start
        LEFT JOIN mimiciv_derived.weight_durations w
          ON w.stay_id = g.stay_id
         AND w.starttime < g.hour_start + INTERVAL '1' HOUR AND w.endtime > g.hour_start
        GROUP BY g.stay_id, g.hour
    """).df()


def build_observations(mode: paths.Mode, cohort: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Hourly observations for every cohort stay, lookback rows included."""
    sc = cfg["observations"]
    grid = hourly_grid(cohort, int(sc["lookback_hours"]))

    con = duckdb.connect(str(build_db.db_path(mode)), read_only=True)
    try:
        con.register("grid", grid)
        pieces: list[pd.DataFrame] = []
        for group, columns in sc["features"].items():
            table, key, where = POINT_SOURCES[group]
            pieces.append(_hourly_means(con, table, key, where, columns))
        pieces.append(_sofa(con))
        pieces.append(_urine(con))
        intervals = _intervals(con)
    finally:
        con.close()

    df = grid.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    for piece in pieces:
        df = df.merge(piece, on=["stay_id", "hour"], how="left")
    df = df.merge(intervals, on=["stay_id", "hour"], how="left")
    df["vent_invasive"] = df["vent_invasive"].fillna(0).astype(np.int8)
    df["weight"] = df.groupby("stay_id", sort=False)["weight"].transform(lambda s: s.ffill().bfill())

    static = cohort[["stay_id", "age", "gender"]].assign(female=lambda d: (d["gender"] == "F").astype(np.int8))
    df = df.merge(static[["stay_id", "age", "female"]], on="stay_id", how="left")

    df = df.drop(columns=["hadm_id"]).reset_index(drop=True)
    feature_cols = [c for c in df.columns if c not in KEY_COLUMNS + [IN_TRAJECTORY]]
    return df[KEY_COLUMNS + [IN_TRAJECTORY] + feature_cols]


def write_observations(mode: paths.Mode, df: pd.DataFrame) -> Path:
    out = paths.processed_dir(mode) / OBSERVATIONS_FILE
    df.to_parquet(out, index=False)
    return out


def read_observations(mode: paths.Mode) -> pd.DataFrame:
    return pd.read_parquet(paths.processed_dir(mode) / OBSERVATIONS_FILE)
