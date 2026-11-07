"""Hourly observations: one row per stay-hour with what was measured in that hour.

For each cohort stay, hour ``h`` covers ``[window_start + h, window_start + h + 1)``.
Rows run from ``observations.lookback_hours`` before the trajectory start to the last
hour starting before ``min(window_end, icu_outtime)``. ``in_trajectory`` marks the rows
that belong to the trajectory; the earlier rows exist only so a variant's carry-forward
can seed its first rows. Hour numbering counts from ``window_start`` so ``h`` means the
same time since onset for every stay.

The columns are the shared superset every variant selects from: every clinically
meaningful column of the mimic-code derived tables, grouped in the mode config under
``observations.groups``. Each group names its source columns and the rule that turns the
hour's readings into one value (``mean``, ``last``, ``min``, ``max``, ``sum``); a group
can also keep the hour's minimum of some columns as extra ``<column>_min`` columns.
Readings outside ``observations.plausible_ranges`` are dropped before that aggregation,
so one charting error does not poison the hour. NaN means nothing valid was measured.

Nothing is carried forward here and there are no measured flags. How long a reading
stays valid is a modelling choice, so it lives in the variant stage (``variant.py``).
Values stay in clinical units. Weight is the one exception, filled across the stay
because it is quasi-static. Fluid balance is not here; it is derived from infusions in
the doses stage.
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
MIN_SUFFIX = "_min"

# Point-in-time sources a config group may draw from: name -> (derived table, join key,
# extra WHERE clause). Rows are matched to the hour by ``charttime``.
POINT_SOURCES: dict[str, tuple[str, str, str]] = {
    "vitalsign": ("vitalsign", "stay_id", ""),
    "gcs": ("gcs", "stay_id", ""),
    "chemistry": ("chemistry", "hadm_id", ""),
    "complete_blood_count": ("complete_blood_count", "hadm_id", ""),
    "blood_differential": ("blood_differential", "hadm_id", ""),
    "coagulation": ("coagulation", "hadm_id", ""),
    "bg": ("bg", "hadm_id", "AND t.specimen = 'ART.'"),
    "enzyme": ("enzyme", "hadm_id", ""),
    "cardiac_marker": ("cardiac_marker", "hadm_id", ""),
    "inflammation": ("inflammation", "hadm_id", ""),
    "ventilator_setting": ("ventilator_setting", "stay_id", ""),
    "oxygen_delivery": ("oxygen_delivery", "stay_id", ""),
    "rrt": ("rrt", "stay_id", ""),
    "kdigo_stages": ("kdigo_stages", "stay_id", ""),
}
# ``last`` is the value at the hour's latest reading time; readings that share that time
# (two specimens drawn together) are averaged, so the result does not depend on row order.
RULES = {"mean": "avg({x})", "min": "min({x})", "max": "max({x})", "sum": "sum({x})",
         "last": "avg({x}) FILTER (WHERE charttime = {x}__ct)"}

# Groups built by their own SQL rather than from POINT_SOURCES.
SOFA_COLUMNS = ["sofa_24hours", "respiration_24hours", "coagulation_24hours", "liver_24hours",
                "cardiovascular_24hours", "cns_24hours", "renal_24hours"]
URINE_COLUMNS = ["urine_output"]
INTERVAL_COLUMNS = ["vent_invasive", "vent_noninvasive", "weight"]
STATIC_COLUMNS = ["age", "female", "height", "charlson"]
BUILTIN_GROUPS = {"sofa": SOFA_COLUMNS, "urine_output": URINE_COLUMNS,
                  "intervals": INTERVAL_COLUMNS, "static": STATIC_COLUMNS}


# --- config -------------------------------------------------------------------------

def _columns(spec: list[Any]) -> list[tuple[str, str]]:
    """``(output name, source column)`` pairs; a list entry is a name or ``{name: source}``."""
    out = []
    for entry in spec:
        if isinstance(entry, dict):
            (name, source), = entry.items()
            out.append((str(name), str(source)))
        else:
            out.append((str(entry), str(entry)))
    return out


def feature_groups(cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Observation columns by group, in file order: the config groups (with their
    ``_min`` extras), then ``sofa``, ``urine_output``, ``intervals`` and ``static``.
    A variant names the groups it carries forward; ``intervals`` and ``static`` are
    complete every hour and never carried."""
    groups: dict[str, list[str]] = {}
    for group, spec in cfg["observations"]["groups"].items():
        names = [name for name, _ in _columns(spec["columns"])]
        names += [c + MIN_SUFFIX for c in spec.get("minima", [])]
        groups[group] = names
    for group, cols in BUILTIN_GROUPS.items():
        groups[group] = list(cols)
    return groups


# --- grid ---------------------------------------------------------------------------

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


# --- sources ------------------------------------------------------------------------

def _valid(source: str, name: str, ranges: dict[str, list[float]]) -> str:
    """SQL for one reading, NULL when outside its plausible range."""
    if name in ranges:
        lo, hi = ranges[name]
        return f"CASE WHEN t.{source} BETWEEN {float(lo)} AND {float(hi)} THEN t.{source} END"
    return f"t.{source}"


def _point_group(con: duckdb.DuckDBPyConnection, group: str, spec: dict[str, Any],
                 ranges: dict[str, list[float]]) -> pd.DataFrame:
    """One hourly value per column of a config group, by its rule, plus ``_min`` extras."""
    source = spec.get("source", group)
    if source not in POINT_SOURCES:
        raise ValueError(f"observations.groups.{group}: unknown source {source!r}")
    if spec["rule"] not in RULES:
        raise ValueError(f"observations.groups.{group}: rule must be one of {sorted(RULES)}")
    table, key, where = POINT_SOURCES[source]
    cols = _columns(spec["columns"])
    by_name = dict(cols)
    for c in spec.get("minima", []):
        if c not in by_name:
            raise ValueError(f"observations.groups.{group}: minima column {c!r} not in columns")
    # readings: one row per source row, each column already range-checked
    valid = ", ".join(f"{_valid(src, name, ranges)} AS {name}" for name, src in cols)
    # per column, the latest time with a valid reading in the hour (for the ``last`` rule)
    latest = ", ".join(f"max(CASE WHEN {name} IS NOT NULL THEN charttime END) "
                       f"OVER (PARTITION BY stay_id, hour) AS {name}__ct" for name, _ in cols)
    exprs = [RULES[spec["rule"]].format(x=name) + f" AS {name}" for name, _ in cols]
    exprs += [RULES["min"].format(x=c) + f" AS {c}{MIN_SUFFIX}" for c in spec.get("minima", [])]
    return con.execute(f"""
        WITH readings AS (
            SELECT g.stay_id, g.hour, t.charttime, {valid}
            FROM grid g
            JOIN mimiciv_derived.{table} t
              ON t.{key} = g.{key}
             AND t.charttime >= g.hour_start AND t.charttime < g.hour_start + INTERVAL '1' HOUR
            WHERE 1=1 {where}
        ), timed AS (
            SELECT *, {latest} FROM readings
        )
        SELECT stay_id, hour, {", ".join(exprs)}
        FROM timed
        GROUP BY stay_id, hour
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
    """Ventilation flags and weight for hours overlapping an interval record."""
    return con.execute("""
        SELECT g.stay_id, g.hour,
               max(CASE WHEN v.ventilation_status = 'InvasiveVent' THEN 1 ELSE 0 END) AS vent_invasive,
               max(CASE WHEN v.ventilation_status IN ('NonInvasiveVent', 'HFNC') THEN 1 ELSE 0 END) AS vent_noninvasive,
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


def _static(con: duckdb.DuckDBPyConnection, cohort: pd.DataFrame) -> pd.DataFrame:
    """Per-stay constants: age, sex, height, Charlson comorbidity index."""
    con.register("cohort_keys", cohort[["stay_id", "hadm_id"]])
    extra = con.execute("""
        SELECT k.stay_id, h.height, c.charlson_comorbidity_index AS charlson
        FROM cohort_keys k
        LEFT JOIN mimiciv_derived.first_day_height h ON h.stay_id = k.stay_id
        LEFT JOIN mimiciv_derived.charlson c ON c.hadm_id = k.hadm_id
    """).df()
    static = cohort[["stay_id", "age", "gender"]].assign(female=lambda d: (d["gender"] == "F").astype(np.int8))
    static = static.merge(extra, on="stay_id", how="left")
    static["height"] = static["height"].astype(float)
    return static[["stay_id"] + STATIC_COLUMNS]


def _apply_ranges(df: pd.DataFrame, columns: list[str], ranges: dict[str, list[float]]) -> pd.DataFrame:
    """Pandas-side range check for the built-in groups (point groups filter in SQL)."""
    for c in columns:
        if c in ranges and c in df.columns:
            lo, hi = ranges[c]
            df[c] = df[c].where(df[c].between(lo, hi))
    return df


# --- build --------------------------------------------------------------------------

def build_observations(mode: paths.Mode, cohort: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Hourly observations for every cohort stay, lookback rows included."""
    oc = cfg["observations"]
    ranges = {k: list(v) for k, v in (oc.get("plausible_ranges") or {}).items()}
    grid = hourly_grid(cohort, int(oc["lookback_hours"]))

    con = duckdb.connect(str(build_db.db_path(mode)), read_only=True)
    try:
        con.register("grid", grid)
        pieces = [_point_group(con, group, spec, ranges) for group, spec in oc["groups"].items()]
        pieces += [_sofa(con), _urine(con), _intervals(con)]
        static = _static(con, cohort)
    finally:
        con.close()

    df = grid.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    for piece in pieces:
        df = df.merge(piece, on=["stay_id", "hour"], how="left")
    df = _apply_ranges(df, URINE_COLUMNS + ["weight"], ranges)
    df["vent_invasive"] = df["vent_invasive"].fillna(0).astype(np.int8)
    df["vent_noninvasive"] = df["vent_noninvasive"].fillna(0).astype(np.int8)
    df["weight"] = df.groupby("stay_id", sort=False)["weight"].transform(lambda s: s.ffill().bfill())
    df = df.merge(_apply_ranges(static, ["height"], ranges), on="stay_id", how="left")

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
