"""Tuples stage: the (s, a, r, s', done) file for one variant.

Steps, in ``build_tuples``:

1. Split by ``subject_id`` (shared layer, ``split:`` in the mode config): EHR2Path's
   released lists when ``split.released_lists`` names the unzipped ``precomputed_data``
   folder of its ``data`` release, else (and for subjects absent from the lists) a
   seeded hash split with the fractions in ``split.fallback``.
2. Variant choices (``variant.py``): the window of the stay, the clock, the readings
   summarised and carried forward per step, the chosen features, the two doses
   composed from the interval signals.
3. Fit the action bin edges on training rows only, apply them to every row.
4. Rewards and ``done`` on the last step of each stay.
5. Optionally fill remaining NaN state features with the training-split median
   (``state.impute``), keeping the ``_measured`` indicators.

The next state is the next row of the same stay (rows are sorted by stay and step,
with no gaps) unless ``done`` is set; ``dt_hours`` is the time to it, for discounting. Columns follow ``schema.py``; everything not
listed there is a state feature. Outputs go to ``processed/variants/<name>/`` with the
resolved variant config and its hash, so a result always names the dataset it used,
and with the hourly states and actions of step 2 so the variant's choices can be seen
before the step aggregation and the bins.
Choices and open points: ``docs/data_choices.md`` D.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import yaml

from sepsis import config, paths
from sepsis.data import facts
from sepsis.mdp import rewards, schema, variant

TUPLES_FILE = "tuples.parquet"
# per step, after carry-forward and selection, before bins
STATES_FILE = "states.parquet"
ACTIONS_FILE = "actions.parquet"  # per step, the two composed doses, before bins
SUMMARY_FILE = "tuples_summary.json"
MEDIANS_FILE = "impute_medians.json"
VARIANT_FILE = "variant.yaml"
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
    return pd.Series(
        np.select([u < cuts[0], u < cuts[1]], ["train", "val"], "test"),
        index=subject_ids.index,
    )


def read_released_split(folder: Path) -> pd.Series:
    """``subject_id -> split`` from EHR2Path's released lists.

    ``folder`` is the unzipped ``precomputed_data`` folder of the EHR2Path ``data``
    release (``sepsis/dynamics/ehr2path/README.md`` has the download). It holds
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


def assign_split(
    cohort: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.Series, dict[str, int]]:
    """Split per cohort row (indexed like ``cohort``) and how many subjects came from each source."""
    sc = cfg["split"]
    released = sc.get("released_lists")
    split = pd.Series(pd.NA, index=cohort.index, dtype="object")
    if released:
        # absolute paths pass through
        lookup = read_released_split(paths.REPO_ROOT / released)
        split = cohort["subject_id"].map(lookup)
    missing = split.isna()
    split[missing] = fallback_split(cohort.loc[missing, "subject_id"], sc["fallback"])
    return split.astype(str), {
        "released": int((~missing).sum()),
        "fallback": int(missing.sum()),
    }


# --- imputation -----------------------------------------------------------------------


def fit_medians(df: pd.DataFrame, train: pd.Series) -> dict[str, float]:
    cols = [c for c in schema.state_columns(df.columns) if df[c].isna().any()]
    med = df.loc[train, cols].median()
    # all-NaN in train -> global median -> 0
    med = med.fillna(df[cols].median()).fillna(0.0)
    return {c: float(v) for c, v in med.items()}


def apply_medians(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    return df.fillna(value=medians)


# --- build ----------------------------------------------------------------------------


class VariantBuild(NamedTuple):
    """What one variant build produces. ``states`` and ``actions`` are the per-step
    intermediates (after summarising, carry-forward, selection and composition, before
    the bins), kept so a variant's choices can be inspected."""

    tuples: pd.DataFrame
    bins: dict[str, Any]
    medians: dict[str, float] | None
    summary: dict[str, Any]
    states: pd.DataFrame
    actions: pd.DataFrame


def build_tuples(
    cohort: pd.DataFrame,
    readings: pd.DataFrame,
    intervals: pd.DataFrame,
    cfg: dict[str, Any],
    vcfg: dict[str, Any],
) -> VariantBuild:
    """Build variant ``vcfg`` on the shared layer ``cfg`` from the facts files."""
    scfg, acfg, rcfg = vcfg["state"], vcfg["actions"], vcfg["reward"]
    flags = bool(scfg.get("measured_flags", True))
    lookback = int(cfg["observations"]["lookback_hours"])

    windows = variant.stay_windows(cohort, vcfg.get("window") or {})
    coh = cohort[cohort["stay_id"].isin(windows["stay_id"])]
    split, sources = assign_split(coh, cfg)
    meta = coh[[schema.STAY_ID, schema.DIED_IN_HOSPITAL]].assign(
        **{schema.SPLIT: split.values}
    )

    steps = variant.make_steps(
        windows,
        vcfg["step"],
        lookback,
        readings,
        intervals,
        facts.feature_groups(cfg),
    )
    st = variant.summarise_state(readings, steps, cfg, vcfg)
    st = variant.context_and_static(intervals, coh, st)
    st = variant.select_features(st, scfg.get("features"), flags)
    in_window = steps[steps["in_window"]]
    ac = variant.summarise_actions(intervals, in_window, acfg)
    keys = ["stay_id", "k", "t_start", "t_end"]
    df = st.merge(ac, on=keys, how="left").merge(meta, on=schema.STAY_ID, how="left")
    assert df[variant.DOSE_COLUMNS].notna().all().all(), "doses must cover every step"
    df[schema.DT_HOURS] = (df["t_end"] - df["t_start"]).astype(float)
    df = df.rename(columns={"t_start": schema.HOUR}).drop(columns=["k", "t_end"])
    df[schema.SUBJECT_ID] = df[schema.STAY_ID].map(
        coh.set_index(schema.STAY_ID)[schema.SUBJECT_ID]
    )
    if np.allclose(df[schema.HOUR], np.round(df[schema.HOUR])):
        df[schema.HOUR] = np.round(df[schema.HOUR]).astype(int)
    df = df.sort_values([schema.STAY_ID, schema.HOUR]).reset_index(drop=True)

    train = df[schema.SPLIT] == "train"
    bins = variant.fit_bins(df[train], vcfg)
    bins.update({"fitted_on": "train", "step": vcfg["step"]})
    df = variant.apply_bins(df, bins)
    df = rewards.add_rewards(df, rcfg)

    medians = None
    impute = scfg.get("impute")
    if impute == "train_median":
        medians = fit_medians(df, train)
        df = apply_medians(df, medians)
    elif impute not in (None, False, "none"):
        raise ValueError(f"unknown state.impute {impute!r}")

    fixed = [
        schema.SUBJECT_ID,
        schema.STAY_ID,
        schema.HOUR,
        schema.DT_HOURS,
        schema.ACTION,
        schema.VASO_BIN,
        schema.FLUID_BIN,
        schema.VASO_RAW,
        schema.FLUID_RAW,
        schema.REWARD,
        schema.DONE,
        schema.DIED_IN_HOSPITAL,
        schema.SPLIT,
    ]
    df = df[fixed + schema.state_columns(df.columns)].reset_index(drop=True)
    df[schema.DIED_IN_HOSPITAL] = df[schema.DIED_IN_HOSPITAL].astype(np.int8)
    summary = {"variant": vcfg["name"], "variant_hash": config.variant_hash(vcfg)}
    summary.update(_summary(df, sources, vcfg["step"]))
    return VariantBuild(df, bins, medians, summary, st, ac)


def _summary(
    df: pd.DataFrame, sources: dict[str, int], step: dict[str, Any]
) -> dict[str, Any]:
    per_stay = df.groupby(schema.STAY_ID)
    steps = per_stay.size()
    by_split = df.drop_duplicates(schema.STAY_ID).groupby(schema.SPLIT)
    return {
        "step": step,
        "n_rows": int(len(df)),
        "n_stays": int(df[schema.STAY_ID].nunique()),
        "n_state_columns": len(schema.state_columns(df.columns)),
        "split_sources": sources,
        "stays_per_split": {k: int(v) for k, v in by_split.size().items()},
        "mortality_per_split": {
            k: round(float(v), 3)
            for k, v in by_split[schema.DIED_IN_HOSPITAL].mean().items()
        },
        "steps_per_stay": {
            "min": int(steps.min()),
            "median": float(steps.median()),
            "max": int(steps.max()),
        },
        "dt_hours": {
            "min": round(float(df[schema.DT_HOURS].min()), 4),
            "median": round(float(df[schema.DT_HOURS].median()), 4),
            "max": round(float(df[schema.DT_HOURS].max()), 4),
        },
        "vaso_bin_counts": {
            int(k): int(v)
            for k, v in df[schema.VASO_BIN].value_counts().sort_index().items()
        },
        "fluid_bin_counts": {
            int(k): int(v)
            for k, v in df[schema.FLUID_BIN].value_counts().sort_index().items()
        },
        "nan_state_cells": int(df[schema.state_columns(df.columns)].isna().sum().sum()),
    }


def write_tuples(mode: paths.Mode, vcfg: dict[str, Any], build: VariantBuild) -> Path:
    """Write the variant's folder: tuples, the hourly states and actions it was built
    from, bins, medians, summary and the resolved config."""
    out = paths.variant_dir(mode, vcfg["name"])
    out.mkdir(parents=True, exist_ok=True)
    build.tuples.to_parquet(out / TUPLES_FILE, index=False)
    build.states.to_parquet(out / STATES_FILE, index=False)
    build.actions.to_parquet(out / ACTIONS_FILE, index=False)
    (out / variant.BIN_EDGES_FILE).write_text(json.dumps(build.bins, indent=2) + "\n")
    (out / SUMMARY_FILE).write_text(json.dumps(build.summary, indent=2) + "\n")
    (out / VARIANT_FILE).write_text(yaml.safe_dump(vcfg, sort_keys=False))
    if build.medians is not None:
        (out / MEDIANS_FILE).write_text(json.dumps(build.medians, indent=2) + "\n")
    return out / TUPLES_FILE


def read_tuples(mode: paths.Mode, variant_name: str = "default") -> pd.DataFrame:
    return pd.read_parquet(paths.variant_dir(mode, variant_name) / TUPLES_FILE)


def read_states(mode: paths.Mode, variant_name: str = "default") -> pd.DataFrame:
    """The variant's hourly states: carried forward, flagged, selected; not yet aggregated."""
    return pd.read_parquet(paths.variant_dir(mode, variant_name) / STATES_FILE)


def read_actions(mode: paths.Mode, variant_name: str = "default") -> pd.DataFrame:
    """The variant's hourly composed doses; not yet aggregated or binned."""
    return pd.read_parquet(paths.variant_dir(mode, variant_name) / ACTIONS_FILE)
