"""States stage: one row per stay-hour with vitals, labs, SOFA and static features.

For each cohort stay, hour ``h`` covers ``[window_start + h, window_start + h + 1)``.
Rows run from the first hour at or after ``trajectory_start`` to the last hour
starting before ``min(window_end, icu_outtime)``. Hour numbering counts from
``window_start`` so ``h`` means the same time since onset for every stay.

Per feature: readings inside the hour are averaged; hours with no reading carry
the last value forward for at most ``locf_hours`` (per group, from the config);
``<feature>_measured`` is 1 when the hour had a reading of its own. Values stay
in clinical units with NaN where nothing is known. Normalisation and imputation
belong to the consumers (workstream 2) because they depend on the split.

Fluid balance is not here; it is derived from infusions in the actions stage.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from sepsis_mpc import paths
from sepsis_mpc.data import build_db

STATES_FILE = "states.parquet"
KEY_COLUMNS = ["subject_id", "stay_id", "hour", "hour_start"]
MEASURED_SUFFIX = "_measured"

# Point-in-time sources: group -> (derived table, join key, extra WHERE clause).
# Features in each group are listed in the config under states.features.<group>.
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
            "in_trajectory": hours >= hf,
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


def _carry_forward(df: pd.DataFrame, columns: list[str], limit: int | None) -> pd.DataFrame:
    for c in columns:
        df[c + MEASURED_SUFFIX] = df[c].notna().astype(np.int8)
    df[columns] = df.groupby("stay_id", sort=False)[columns].ffill(limit=limit)
    return df


def build_states(mode: paths.Mode, cohort: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    sc = cfg["states"]
    locf = sc["locf_hours"]
    lookback = max(v for v in locf.values() if v is not None)
    grid = hourly_grid(cohort, lookback)

    con = duckdb.connect(str(build_db.db_path(mode)), read_only=True)
    try:
        con.register("grid", grid)
        pieces: list[tuple[pd.DataFrame, list[str], int | None]] = []
        for group, columns in sc["features"].items():
            table, key, where = POINT_SOURCES[group]
            pieces.append((_hourly_means(con, table, key, where, columns), columns, locf[group]))
        pieces.append((_sofa(con), SOFA_COLUMNS, locf["sofa"]))
        pieces.append((_urine(con), ["urine_output"], locf["urine_output"]))
        intervals = _intervals(con)
    finally:
        con.close()

    df = grid.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    for piece, columns, limit in pieces:
        df = df.merge(piece, on=["stay_id", "hour"], how="left")
        df = _carry_forward(df, columns, limit)
    df = df.merge(intervals, on=["stay_id", "hour"], how="left")
    df["vent_invasive"] = df["vent_invasive"].fillna(0).astype(np.int8)
    df["weight"] = df.groupby("stay_id", sort=False)["weight"].transform(lambda s: s.ffill().bfill())

    static = cohort[["stay_id", "age", "gender"]].assign(female=lambda d: (d["gender"] == "F").astype(np.int8))
    df = df.merge(static[["stay_id", "age", "female"]], on="stay_id", how="left")

    df = df[df["in_trajectory"]].drop(columns=["in_trajectory", "hadm_id"]).reset_index(drop=True)
    feature_cols = [c for c in df.columns if c not in KEY_COLUMNS]
    return df[KEY_COLUMNS + feature_cols]


def write_states(mode: paths.Mode, df: pd.DataFrame) -> Path:
    out = paths.processed_dir(mode) / STATES_FILE
    df.to_parquet(out, index=False)
    return out


def read_states(mode: paths.Mode) -> pd.DataFrame:
    return pd.read_parquet(paths.processed_dir(mode) / STATES_FILE)
