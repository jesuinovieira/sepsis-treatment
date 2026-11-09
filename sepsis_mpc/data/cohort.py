"""Cohort stage: Sepsis-3 ICU stays, whole stay, anchored at sepsis onset.

Reads the mimic-code derived tables in ``mimic.duckdb`` (``sepsis3``,
``icustay_detail``, ``code_status``) and applies the filters from the config
in order, recording the count after each. Onset is the suspected-infection
time, the Sepsis-3 time zero. Writes one row per included stay to
``cohort.parquet`` and aggregate counts to ``cohort_summary.json``. No patient
level data goes in the summary.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from sepsis_mpc import paths
from sepsis_mpc.data import build_db

COHORT_FILE = "cohort.parquet"
SUMMARY_FILE = "cohort_summary.json"

COHORT_COLUMNS = [
    "subject_id",
    "hadm_id",
    "stay_id",
    "gender",
    "age",
    "admittime",
    "dischtime",
    "deathtime",
    "dod",
    "icu_intime",
    "icu_outtime",
    "onset_time",
    "sofa_time",
    "sofa_at_onset",
    "died_in_hospital",
    "cmo_time",  # first comfort-measures-only order, NaT when none
    "height",
    "charlson",  # per-stay static facts for the state
]

_CANDIDATES_SQL = """
SELECT
    d.subject_id, d.hadm_id, d.stay_id, d.gender,
    d.admission_age AS age,
    d.admittime, d.dischtime, a.deathtime, d.dod,
    d.icu_intime, d.icu_outtime, d.first_icu_stay,
    s.suspected_infection_time AS onset_time,
    s.sofa_time, s.sofa_score AS sofa_at_onset,
    d.hospital_expire_flag::INTEGER AS died_in_hospital,
    h.height, c.charlson_comorbidity_index AS charlson
FROM mimiciv_derived.sepsis3 s
JOIN mimiciv_derived.icustay_detail d USING (stay_id)
JOIN mimiciv_hosp.admissions a USING (hadm_id)
LEFT JOIN mimiciv_derived.first_day_height h ON h.stay_id = d.stay_id
LEFT JOIN mimiciv_derived.charlson c ON c.hadm_id = d.hadm_id
WHERE s.sepsis3
"""

_CMO_SQL = """
SELECT stay_id, min(charttime) AS cmo_time
FROM mimiciv_derived.code_status
WHERE cmo = 1
GROUP BY stay_id
"""


def _apply_filters(
    df: pd.DataFrame, cmo: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, int]]:
    c = cfg["cohort"]
    tol = pd.Timedelta(hours=c["onset_max_hours_before_icu"])

    counts = {"sepsis3": len(df)}
    if c["adults_only"]:
        df = df[df["age"] >= 18]
        counts["adults"] = len(df)
    if c["first_icu_stay_only"]:
        # mimic-code's first_icu_stay flag is per hospital admission; we want one
        # trajectory per patient, so keep the earliest Sepsis-3 stay per subject_id.
        df = df.sort_values(["subject_id", "icu_intime"]).drop_duplicates(
            "subject_id", keep="first"
        )
        counts["first_sepsis_icu_stay_per_patient"] = len(df)

    df = df[
        (df["onset_time"] >= df["icu_intime"] - tol)
        & (df["onset_time"] <= df["icu_outtime"])
    ]
    counts["onset_near_icu_stay"] = len(df)

    # The window of the stay a trajectory uses, and what to do with a comfort-care
    # order inside it, are variant choices (configs/variants/<name>.yaml, `window:`).
    # The cohort keeps the whole stay and records the first comfort-care time.
    df = df.merge(cmo, on="stay_id", how="left")

    df = df.sort_values("stay_id").reset_index(drop=True)
    df["height"] = df["height"].astype(float)
    return df[COHORT_COLUMNS], counts


def _summary(df: pd.DataFrame, counts: dict[str, int]) -> dict[str, Any]:
    icu_hours = (df["icu_outtime"] - df["icu_intime"]).dt.total_seconds() / 3600
    return {
        "counts_after_each_filter": counts,
        "n_stays": int(len(df)),
        "n_subjects": int(df["subject_id"].nunique()),
        "age_mean": round(float(df["age"].mean()), 1),
        "age_sd": round(float(df["age"].std()), 1),
        "female_fraction": round(float((df["gender"] == "F").mean()), 3),
        "in_hospital_mortality": round(float(df["died_in_hospital"].mean()), 3),
        "onset_before_icu_admission_fraction": round(
            float((df["onset_time"] < df["icu_intime"]).mean()), 3
        ),
        "sofa_at_onset_median": float(df["sofa_at_onset"].median()),
        "icu_hours_median": round(float(icu_hours.median()), 1),
        "comfort_care_order_fraction": round(float(df["cmo_time"].notna().mean()), 3),
    }


def build_cohort(
    mode: paths.Mode, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    con = duckdb.connect(str(build_db.db_path(mode)), read_only=True)
    try:
        candidates = con.execute(_CANDIDATES_SQL).df()
        cmo = con.execute(_CMO_SQL).df()
    finally:
        con.close()
    df, counts = _apply_filters(candidates, cmo, cfg)
    return df, _summary(df, counts)


def write_cohort(
    mode: paths.Mode, df: pd.DataFrame, summary: dict[str, Any]
) -> tuple[Path, Path]:
    out = paths.processed_dir(mode)
    cohort_path, summary_path = out / COHORT_FILE, out / SUMMARY_FILE
    df.to_parquet(cohort_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return cohort_path, summary_path


def read_cohort(mode: paths.Mode) -> pd.DataFrame:
    return pd.read_parquet(paths.processed_dir(mode) / COHORT_FILE)
