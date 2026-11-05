"""Tuples stage: the (s, a, r, s', done) file workstreams 2 and 3 consume.

Steps, in ``build_tuples``:

1. Split by ``subject_id``: EHR2Path's released lists when ``split.released_lists``
   names the unzipped ``precomputed_data`` folder of its ``data`` release, else (and
   for subjects absent from the lists) a seeded hash split with the fractions in
   ``split.fallback``.
2. Aggregate the hourly states and continuous actions to the decision step
   (``tuples.decision_step_hours``): the state is the row at the step's first
   available hour, fluid is summed and vasopressor maxed over the step, a partial
   last step is kept. Step 1 is the identity.
3. Fit the action bin edges on training rows only, apply them to every row.
4. Rewards and ``done`` on the last step of each stay.
5. Optionally fill remaining NaN state features with the training-split median
   (``tuples.impute``), keeping the ``_measured`` indicators.

The next state is the next row of the same stay (rows are sorted by stay and step,
with no gaps) unless ``done`` is set. Columns follow ``schema.py``; everything not
listed there is a state feature. Choices and open points: ``docs/data_choices.md`` D.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sepsis_mpc import paths
from sepsis_mpc.data import actions, rewards, schema, states

TUPLES_FILE = "tuples.parquet"
SUMMARY_FILE = "tuples_summary.json"
MEDIANS_FILE = "impute_medians.json"
SPLITS = ("train", "val", "test")
RELEASED_LIST_FILES = {s: f"{s}_paths.json" for s in SPLITS}
_STAY_NAME = re.compile(r"stay_(\d+)_(\d+)\.json$")


# --- split -----------------------------------------------------------------------------

def _hash_unit(subject_id: int, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{subject_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def fallback_split(subject_ids: pd.Series, fallback: dict[str, Any]) -> pd.Series:
    """Stable per-subject split: adding or removing subjects never moves the others."""
    fr = fallback["fractions"]
    cuts = np.cumsum([fr["train"], fr["val"], fr["test"]])
    assert abs(cuts[-1] - 1.0) < 1e-9, "fallback fractions must sum to 1"
    u = subject_ids.map(lambda s: _hash_unit(int(s), int(fallback["seed"])))
    return pd.Series(np.select([u < cuts[0], u < cuts[1]], ["train", "val"], "test"), index=subject_ids.index)


def read_released_split(folder: Path) -> pd.Series:
    """``subject_id -> split`` from EHR2Path's released lists.

    ``folder`` is the unzipped ``precomputed_data`` folder of the EHR2Path ``data``
    release (``sepsis_mpc/ehr2path/README.md`` has the download). It holds
    ``train_paths.json``, ``val_paths.json`` and ``test_paths.json``, each a JSON list
    of stay names like ``/stay_<subject_id>_<hadm_id>.json``; a patient's split is the
    list they are in and the subject id is the first number in the name. The
    ``*_sample_timepoint_paths*`` files next to them list trained hours only and miss
    patients, so they are not read.

    A subject with admissions in several lists gets the most-seen one (train before
    val before test): the released model has seen that patient, so they must not be
    evaluated on.
    """
    folder = Path(folder)
    rows: list[tuple[int, str]] = []
    for split, name in RELEASED_LIST_FILES.items():
        file = folder / name
        if not file.is_file():
            raise FileNotFoundError(f"released split list missing: {file}")
        with open(file, encoding="utf-8") as f:
            names = json.load(f)
        for n in names:
            m = _STAY_NAME.search(str(n))
            if m is None:
                raise ValueError(f"unexpected stay name in {file}: {n!r}")
            rows.append((int(m.group(1)), split))
    df = pd.DataFrame(rows, columns=["subject_id", "split"])
    df["_rank"] = df["split"].map({s: i for i, s in enumerate(SPLITS)})
    df = df.sort_values(["subject_id", "_rank"]).drop_duplicates("subject_id")
    return df.set_index("subject_id")["split"]


def assign_split(cohort: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.Series, dict[str, int]]:
    """Split per cohort row (indexed like ``cohort``) and how many subjects came from each source."""
    sc = cfg["split"]
    released = sc.get("released_lists")
    split = pd.Series(pd.NA, index=cohort.index, dtype="object")
    if released:
        lookup = read_released_split(paths.REPO_ROOT / released)   # absolute paths pass through
        split = cohort["subject_id"].map(lookup)
    missing = split.isna()
    split[missing] = fallback_split(cohort.loc[missing, "subject_id"], sc["fallback"])
    return split.astype(str), {"released": int((~missing).sum()), "fallback": int(missing.sum())}


# --- aggregation ----------------------------------------------------------------------

def aggregate_steps(st: pd.DataFrame, ac: pd.DataFrame, step_hours: int) -> pd.DataFrame:
    """One row per stay-step. State from the step's first available hour; doses summed / maxed."""
    df = st.merge(ac[states.KEY_COLUMNS + actions.DOSE_COLUMNS], on=states.KEY_COLUMNS, how="left")
    assert len(df) == len(st) and df[actions.DOSE_COLUMNS].notna().all().all(), "actions must cover every state row"
    df = df.sort_values([schema.STAY_ID, schema.HOUR]).reset_index(drop=True)
    if step_hours == 1:
        return df.drop(columns=["hour_start"])
    df["_step"] = df[schema.HOUR] // step_hours
    grp = df.groupby([schema.STAY_ID, "_step"], sort=True)
    first = grp.head(1).set_index([schema.STAY_ID, "_step"])
    doses = grp.agg({schema.FLUID_RAW: "sum", schema.VASO_RAW: "max"})
    out = first.drop(columns=actions.DOSE_COLUMNS + ["hour_start"]).join(doses).reset_index().drop(columns="_step")
    return out.sort_values([schema.STAY_ID, schema.HOUR]).reset_index(drop=True)


# --- imputation -----------------------------------------------------------------------

def fit_medians(df: pd.DataFrame, train: pd.Series) -> dict[str, float]:
    cols = [c for c in schema.state_columns(df.columns) if df[c].isna().any()]
    med = df.loc[train, cols].median()
    med = med.fillna(df[cols].median()).fillna(0.0)   # all-NaN in train -> global median -> 0
    return {c: float(v) for c, v in med.items()}


def apply_medians(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    return df.fillna(value=medians)


# --- build ----------------------------------------------------------------------------

def build_tuples(cohort: pd.DataFrame, st: pd.DataFrame, ac: pd.DataFrame, cfg: dict[str, Any]
                 ) -> tuple[pd.DataFrame, dict[str, Any], dict[str, float] | None, dict[str, Any]]:
    """Returns (tuples, bins, medians or None, summary)."""
    tc = cfg["tuples"]
    step_hours = int(tc["decision_step_hours"])
    split, sources = assign_split(cohort, cfg)
    meta = cohort[[schema.STAY_ID, schema.DIED_IN_HOSPITAL]].assign(**{schema.SPLIT: split.values})

    df = aggregate_steps(st, ac, step_hours).merge(meta, on=schema.STAY_ID, how="left")
    train = df[schema.SPLIT] == "train"
    bins = actions.fit_bins(df[train], cfg)
    bins.update({"fitted_on": "train", "decision_step_hours": step_hours})
    df = actions.apply_bins(df, bins)
    df = rewards.add_rewards(df, cfg)

    medians = None
    if tc.get("impute") == "train_median":
        medians = fit_medians(df, train)
        df = apply_medians(df, medians)
    elif tc.get("impute") not in (None, False, "none"):
        raise ValueError(f"unknown tuples.impute {tc.get('impute')!r}")

    fixed = [schema.SUBJECT_ID, schema.STAY_ID, schema.HOUR, schema.ACTION, schema.VASO_BIN, schema.FLUID_BIN,
             schema.VASO_RAW, schema.FLUID_RAW, schema.REWARD, schema.DONE, schema.DIED_IN_HOSPITAL, schema.SPLIT]
    df = df[fixed + schema.state_columns(df.columns)].reset_index(drop=True)
    df[schema.DIED_IN_HOSPITAL] = df[schema.DIED_IN_HOSPITAL].astype(np.int8)
    return df, bins, medians, _summary(df, sources, step_hours)


def _summary(df: pd.DataFrame, sources: dict[str, int], step_hours: int) -> dict[str, Any]:
    per_stay = df.groupby(schema.STAY_ID)
    steps = per_stay.size()
    by_split = df.drop_duplicates(schema.STAY_ID).groupby(schema.SPLIT)
    return {
        "decision_step_hours": step_hours,
        "n_rows": int(len(df)),
        "n_stays": int(df[schema.STAY_ID].nunique()),
        "n_state_columns": len(schema.state_columns(df.columns)),
        "split_sources": sources,
        "stays_per_split": {k: int(v) for k, v in by_split.size().items()},
        "mortality_per_split": {k: round(float(v), 3) for k, v in by_split[schema.DIED_IN_HOSPITAL].mean().items()},
        "steps_per_stay": {"min": int(steps.min()), "median": float(steps.median()), "max": int(steps.max())},
        "vaso_bin_counts": {int(k): int(v) for k, v in df[schema.VASO_BIN].value_counts().sort_index().items()},
        "fluid_bin_counts": {int(k): int(v) for k, v in df[schema.FLUID_BIN].value_counts().sort_index().items()},
        "nan_state_cells": int(df[schema.state_columns(df.columns)].isna().sum().sum()),
    }


def write_tuples(mode: paths.Mode, df: pd.DataFrame, bins: dict[str, Any],
                 medians: dict[str, float] | None, summary: dict[str, Any]) -> Path:
    out = paths.processed_dir(mode)
    df.to_parquet(out / TUPLES_FILE, index=False)
    (out / actions.BIN_EDGES_FILE).write_text(json.dumps(bins, indent=2) + "\n")
    (out / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n")
    if medians is not None:
        (out / MEDIANS_FILE).write_text(json.dumps(medians, indent=2) + "\n")
    return out / TUPLES_FILE


def read_tuples(mode: paths.Mode) -> pd.DataFrame:
    return pd.read_parquet(paths.processed_dir(mode) / TUPLES_FILE)
