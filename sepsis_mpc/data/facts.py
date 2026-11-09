"""Facts at native resolution: every valid reading and every interval record of each
cohort stay, over the whole ICU stay plus a lookback before admission.

Two long-format files, built once per mode and shared by every variant:

* ``readings.parquet``: one row per measurement. ``stay_id``, ``charttime``,
  ``t_hours`` (hours since sepsis onset, negative before it), ``group`` (the config
  group it came from), ``feature``, ``value``. A reading outside its plausible range
  is dropped here, so nothing downstream ever sees it. Nothing is aggregated.
* ``intervals.parquet``: one row per record with a start and an end. ``stay_id``,
  ``signal``, ``kind`` (``rate`` for infusion rates, ``amount`` for volumes given
  over the interval, ``flag`` for something being on, ``value`` for a measurement
  that holds over the interval), ``starttime``, ``endtime``, ``start_hours``,
  ``end_hours``, ``value``. Vasopressor rates by agent and as the norepinephrine
  equivalent, fluid volumes by order category, antibiotic orders, ventilation
  status and weight.

Infusion segments are kept as mimic-code keeps them: a dose change is the end of one
segment and the start of the next, and no segment is dropped for its status. The only
records dropped are those whose end precedes their start.

Which features exist, by group, is ``feature_groups``: the config groups plus the
built-in ``sofa``, ``urine_output``, ``intervals`` and ``static`` groups. The variant
stage (``variant.py``) summarises these files on its own clock; nothing else reads them.
Where the facts come from and how they are cleaned: ``configs/data/<mode>.yaml``,
``observations:`` and ``doses:``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from sepsis_mpc import paths
from sepsis_mpc.data import build_db

READINGS_FILE = "readings.parquet"
INTERVALS_FILE = "intervals.parquet"
READING_COLUMNS = ["stay_id", "charttime", "t_hours", "group", "feature", "value"]
INTERVAL_COLUMNS = [
    "stay_id",
    "signal",
    "kind",
    "starttime",
    "endtime",
    "start_hours",
    "end_hours",
    "value",
]

# Point-in-time sources a config group may draw from: name -> (derived table, join key,
# extra WHERE clause on alias ``t``). Rows carry a ``charttime``. ICU-charted tables join
# on ``stay_id``. Hospital lab tables join on ``subject_id`` plus the span's time window:
# labs drawn in the emergency department have no ``hadm_id`` yet, and a ``hadm_id`` join
# would lose them (mimic-code's ``first_day_lab`` joins the same way). The cohort has one
# stay per subject, so the join cannot duplicate a reading.
POINT_SOURCES: dict[str, tuple[str, str, str]] = {
    "vitalsign": ("vitalsign", "stay_id", ""),
    "gcs": ("gcs", "stay_id", ""),
    "chemistry": ("chemistry", "subject_id", ""),
    "complete_blood_count": ("complete_blood_count", "subject_id", ""),
    "blood_differential": ("blood_differential", "subject_id", ""),
    "coagulation": ("coagulation", "subject_id", ""),
    "bg": ("bg", "subject_id", "AND t.specimen = 'ART.'"),
    "enzyme": ("enzyme", "subject_id", ""),
    "cardiac_marker": ("cardiac_marker", "subject_id", ""),
    "inflammation": ("inflammation", "subject_id", ""),
    "ventilator_setting": ("ventilator_setting", "stay_id", ""),
    "oxygen_delivery": ("oxygen_delivery", "stay_id", ""),
    "rrt": ("rrt", "stay_id", ""),
    "kdigo_stages": ("kdigo_stages", "stay_id", ""),
}
# Groups built by their own SQL, not from a config group.
SOFA_COLUMNS = [
    "sofa_24hours",
    "respiration_24hours",
    "coagulation_24hours",
    "liver_24hours",
    "cardiovascular_24hours",
    "cns_24hours",
    "renal_24hours",
]
URINE_COLUMN = "urine_output"
VENT_SIGNALS = {
    "vent_invasive": ["InvasiveVent"],
    "vent_noninvasive": ["NonInvasiveVent", "HFNC"],
}
ANTIBIOTIC_SIGNAL = "antibiotic_active"
WEIGHT_SIGNAL = "weight"
# Feature groups built in code rather than from ``observations.groups``.
URINE_FEATURES = [URINE_COLUMN]
INTERVAL_FEATURES = list(VENT_SIGNALS) + [WEIGHT_SIGNAL]
STATIC_FEATURES = ["age", "female", "height", "charlson"]
BUILTIN_GROUPS = {
    "sofa": SOFA_COLUMNS,
    "urine_output": URINE_FEATURES,
    "intervals": INTERVAL_FEATURES,
    "static": STATIC_FEATURES,
}
# Suffixes of the columns the variant stage derives; defined here so every consumer agrees.
MEASURED_SUFFIX = "_measured"
MIN_SUFFIX = "_min"
_NAME = re.compile(r"[a-z][a-z0-9_]*")


# --- config helpers -------------------------------------------------------------------


def columns(spec: list[Any]) -> list[tuple[str, str]]:
    """``(output name, source column)`` pairs; a list entry is a name or ``{name: source}``."""
    out = []
    for entry in spec:
        if isinstance(entry, dict):
            ((name, source),) = entry.items()
            out.append((str(name), str(source)))
        else:
            out.append((str(entry), str(entry)))
    return out


def feature_groups(cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Feature names by group, in file order: the config groups (with their ``_min``
    extras), then ``sofa``, ``urine_output``, ``intervals`` and ``static``. A variant
    names the groups it carries forward; ``intervals`` and ``static`` are complete at
    every step and never carried."""
    groups: dict[str, list[str]] = {}
    for group, spec in cfg["observations"]["groups"].items():
        names = [name for name, _ in columns(spec["columns"])]
        names += [c + MIN_SUFFIX for c in spec.get("minima", [])]
        groups[group] = names
    for group, cols in BUILTIN_GROUPS.items():
        groups[group] = list(cols)
    return groups


def stay_spans(cohort: pd.DataFrame, lookback_hours: int) -> pd.DataFrame:
    """The time span the facts cover per stay: from ``lookback_hours`` before ICU admission
    to one hour after ICU discharge, so the hour in which discharge falls is complete.
    Labs drawn in the emergency department fall in the lookback."""
    return pd.DataFrame(
        {
            "stay_id": cohort["stay_id"],
            "subject_id": cohort["subject_id"],
            "hadm_id": cohort["hadm_id"],
            "onset_time": cohort["onset_time"],
            "span_start": cohort["icu_intime"] - pd.Timedelta(hours=lookback_hours),
            "span_end": cohort["icu_outtime"] + pd.Timedelta(hours=1),
        }
    )


def _hours_since_onset(
    df: pd.DataFrame, time_col: str, spans: pd.DataFrame
) -> pd.Series:
    onset = df["stay_id"].map(spans.set_index("stay_id")["onset_time"])
    return (df[time_col] - onset).dt.total_seconds() / 3600.0


# --- readings -------------------------------------------------------------------------


def _valid(source: str, name: str, ranges: dict[str, list[float]]) -> str:
    if name in ranges:
        lo, hi = ranges[name]
        return f"CASE WHEN t.{source} BETWEEN {float(lo)} AND {float(hi)} THEN t.{source} END AS {name}"
    return f"t.{source} AS {name}"


def _group_readings(
    con: duckdb.DuckDBPyConnection,
    group: str,
    spec: dict[str, Any],
    ranges: dict[str, list[float]],
) -> pd.DataFrame:
    source = spec.get("source", group)
    if source not in POINT_SOURCES:
        raise ValueError(f"observations.groups.{group}: unknown source {source!r}")
    table, key, where = POINT_SOURCES[source]
    cols = columns(spec["columns"])
    bad = [n for n, _ in cols if not _NAME.fullmatch(n)]
    if bad:
        raise ValueError(
            f"observations.groups.{group}: names must be snake_case identifiers: {bad}"
        )
    exprs = ", ".join(_valid(src, name, ranges) for name, src in cols)
    wide = con.execute(f"""
        SELECT s.stay_id, t.charttime, {exprs}
        FROM spans s
        JOIN mimiciv_derived.{table} t
          ON t.{key} = s.{key}
         AND t.charttime >= s.span_start AND t.charttime < s.span_end
        WHERE 1=1 {where}
    """).df()
    long = wide.melt(
        id_vars=["stay_id", "charttime"], var_name="feature", value_name="value"
    ).dropna(subset=["value"])
    return long.assign(group=group)


def _sofa_readings(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Hourly SOFA rows, timed at the end of their hour (mimic-code's ``endtime``)."""
    cols = ", ".join(f"f.{c}" for c in SOFA_COLUMNS)
    wide = con.execute(f"""
        SELECT s.stay_id, f.endtime AS charttime, {cols}
        FROM spans s
        JOIN mimiciv_derived.sofa f
          ON f.stay_id = s.stay_id
         AND f.endtime > s.span_start AND f.endtime <= s.span_end
    """).df()
    long = wide.melt(
        id_vars=["stay_id", "charttime"], var_name="feature", value_name="value"
    ).dropna(subset=["value"])
    return long.assign(group="sofa")


def _urine_readings(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute("""
        SELECT s.stay_id, u.charttime, u.urineoutput AS value
        FROM spans s
        JOIN mimiciv_derived.urine_output u
          ON u.stay_id = s.stay_id
         AND u.charttime >= s.span_start AND u.charttime < s.span_end
        WHERE u.urineoutput IS NOT NULL
    """).df()
    return df.assign(group="urine_output", feature=URINE_COLUMN)


def build_readings(
    mode: paths.Mode, cohort: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Every valid reading of every cohort stay over its span, one row each."""
    oc = cfg["observations"]
    ranges = {k: list(v) for k, v in (oc.get("plausible_ranges") or {}).items()}
    spans = stay_spans(cohort, int(oc["lookback_hours"]))
    con = duckdb.connect(str(build_db.db_path(mode)), read_only=True)
    try:
        con.register("spans", spans)
        pieces = [
            _group_readings(con, g, spec, ranges) for g, spec in oc["groups"].items()
        ]
        pieces += [_sofa_readings(con), _urine_readings(con)]
    finally:
        con.close()
    df = pd.concat(pieces, ignore_index=True)
    df["value"] = df["value"].astype(float)
    df["t_hours"] = _hours_since_onset(df, "charttime", spans)
    df = df.sort_values(
        ["stay_id", "charttime", "group", "feature"], kind="stable"
    ).reset_index(drop=True)
    return df[READING_COLUMNS]


# --- intervals ------------------------------------------------------------------------


def _overlapping(table: str, select: str, where: str = "") -> str:
    return f"""
        SELECT s.stay_id, {select}
        FROM spans s
        JOIN mimiciv_derived.{table} t
          ON t.stay_id = s.stay_id
         AND t.starttime < s.span_end AND t.endtime > s.span_start
        WHERE 1=1 {where}
    """


def _vaso_intervals(
    con: duckdb.DuckDBPyConnection, agents: list[str]
) -> list[pd.DataFrame]:
    bad = [a for a in agents if not _NAME.fullmatch(a)]
    if bad:
        raise ValueError(
            f"vasoactive agent names must be snake_case identifiers: {bad}"
        )
    out = [
        con.execute(
            _overlapping(
                "norepinephrine_equivalent_dose",
                "'vaso_dose' AS signal, 'rate' AS kind, t.starttime, t.endtime, t.norepinephrine_equivalent_dose AS value",
                "AND t.norepinephrine_equivalent_dose IS NOT NULL",
            )
        ).df()
    ]
    for a in agents:
        out.append(
            con.execute(
                _overlapping(
                    "vasoactive_agent",
                    f"'vaso_{a}' AS signal, 'rate' AS kind, t.starttime, t.endtime, t.{a} AS value",
                    f"AND t.{a} IS NOT NULL",
                )
            ).df()
        )
    return out


def _fluid_intervals(
    con: duckdb.DuckDBPyConnection, fcfg: dict[str, Any]
) -> pd.DataFrame:
    signals: dict[str, str] = dict(fcfg["signals"])
    bad = [n for n in signals if not _NAME.fullmatch(n)]
    if bad:
        raise ValueError(f"fluid signal names must be snake_case identifiers: {bad}")
    exclude = [int(i) for i in fcfg.get("exclude_items", [])] or [-1]
    con.register(
        "fluid_signals",
        pd.DataFrame(
            {"signal": list(signals), "ordercategoryname": list(signals.values())}
        ),
    )
    con.register("fluid_excluded", pd.DataFrame({"itemid": exclude}))
    return con.execute("""
        SELECT s.stay_id, fs.signal, 'amount' AS kind, i.starttime, i.endtime, i.amount AS value
        FROM spans s
        JOIN mimiciv_icu.inputevents i
          ON i.stay_id = s.stay_id
         AND i.starttime < s.span_end AND i.endtime > s.span_start
        JOIN fluid_signals fs ON fs.ordercategoryname = i.ordercategoryname
        WHERE i.amountuom = 'ml' AND i.amount > 0
          AND i.itemid NOT IN (SELECT itemid FROM fluid_excluded)
    """).df()


def _antibiotic_intervals(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Antibiotic orders overlapping the span, joined on the hospital admission.

    mimic-code's ``antibiotic`` table only carries a ``stay_id`` when the order *starts*
    inside the ICU stay, so an order begun in the emergency department or on the ward
    has none even while it keeps running in the ICU. The cohort has one ICU stay per
    admission, so the ``hadm_id`` join cannot duplicate an order."""
    return con.execute(f"""
        SELECT s.stay_id, '{ANTIBIOTIC_SIGNAL}' AS signal, 'flag' AS kind, t.starttime, t.stoptime AS endtime, 1.0 AS value
        FROM spans s
        JOIN mimiciv_derived.antibiotic t
          ON t.hadm_id = s.hadm_id
         AND t.starttime < s.span_end AND t.stoptime > s.span_start
    """).df()


def _context_intervals(con: duckdb.DuckDBPyConnection) -> list[pd.DataFrame]:
    out = []
    for signal, statuses in VENT_SIGNALS.items():
        in_list = ", ".join(f"'{s}'" for s in statuses)
        out.append(
            con.execute(
                _overlapping(
                    "ventilation",
                    f"'{signal}' AS signal, 'flag' AS kind, t.starttime, t.endtime, 1.0 AS value",
                    f"AND t.ventilation_status IN ({in_list})",
                )
            ).df()
        )
    out.append(
        con.execute(
            _overlapping(
                "weight_durations",
                f"'{WEIGHT_SIGNAL}' AS signal, 'value' AS kind, t.starttime, t.endtime, t.weight AS value",
                "AND t.weight IS NOT NULL",
            )
        ).df()
    )
    return out


def build_intervals(
    mode: paths.Mode, cohort: pd.DataFrame, cfg: dict[str, Any]
) -> pd.DataFrame:
    """Every interval record overlapping a cohort stay's span, one row each."""
    dc = cfg["doses"]
    spans = stay_spans(cohort, int(cfg["observations"]["lookback_hours"]))
    con = duckdb.connect(str(build_db.db_path(mode)), read_only=True)
    try:
        con.register("spans", spans)
        pieces = _vaso_intervals(con, list(dc.get("vasoactive_agents", [])))
        pieces.append(_fluid_intervals(con, dc["fluids"]))
        if dc.get("antibiotic_flag", False):
            pieces.append(_antibiotic_intervals(con))
        pieces += _context_intervals(con)
    finally:
        con.close()
    df = pd.concat(pieces, ignore_index=True)
    # A few prescription records have their stop charted before their start; they
    # cannot be placed on a timeline and are dropped. Zero-length records are kept.
    df = df[df["endtime"] >= df["starttime"]]
    df["value"] = df["value"].astype(float)
    df["start_hours"] = _hours_since_onset(df, "starttime", spans)
    df["end_hours"] = _hours_since_onset(df, "endtime", spans)
    df = df.sort_values(
        ["stay_id", "signal", "starttime", "endtime"], kind="stable"
    ).reset_index(drop=True)
    return df[INTERVAL_COLUMNS]


# --- files ----------------------------------------------------------------------------


def write_readings(mode: paths.Mode, df: pd.DataFrame) -> Path:
    out = paths.processed_dir(mode) / READINGS_FILE
    df.to_parquet(out, index=False)
    return out


def write_intervals(mode: paths.Mode, df: pd.DataFrame) -> Path:
    out = paths.processed_dir(mode) / INTERVALS_FILE
    df.to_parquet(out, index=False)
    return out


def read_readings(mode: paths.Mode) -> pd.DataFrame:
    return pd.read_parquet(paths.processed_dir(mode) / READINGS_FILE)


def read_intervals(mode: paths.Mode) -> pd.DataFrame:
    return pd.read_parquet(paths.processed_dir(mode) / INTERVALS_FILE)
