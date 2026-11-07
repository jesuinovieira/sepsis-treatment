"""Variant stage: one learning problem from the shared hourly files.

The hourly files hold facts: what was observed each hour (``observations.parquet``)
and what was given each hour (``doses.parquet``). A variant
(``configs/variants/<name>.yaml``) decides how those become a decision problem:

* which observations are state features and how long a reading stays valid
  (``carry_forward``, ``select_features``);
* which dose signals compose each action (``compose_actions``);
* the decision step and how hours aggregate into it (``aggregate_steps``): the state
  from the step's first hour, its mean, or its last hour; a measured flag set when the
  feature was measured anywhere in the step; doses summed or maxed per component;
* the action bins (``fit_bins``, ``apply_bins``): level 0 is a zero dose, levels
  1..n-1 are quantile bins of the non-zero doses, fitted on training rows, and
  ``action = vaso_bin * n_fluid + fluid_bin``.

Rewards, the split and imputation follow in ``tuples.py``. Everything here is cheap,
so variants are built on demand; the hourly files are built once per mode.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from sepsis_mpc import paths
from sepsis_mpc.data import observations, schema

DOSE_COLUMNS = [schema.VASO_RAW, schema.FLUID_RAW]   # the composed pair every variant ends with
BIN_EDGES_FILE = "action_bins.json"
STATE_AGGREGATES = ("first", "mean", "last")
DOSE_AGGREGATES = ("sum", "max", "mean")


# --- state --------------------------------------------------------------------------

def carry_forward(hourly: pd.DataFrame, groups: dict[str, list[str]], caps: dict[str, int | None],
                  flags: bool) -> pd.DataFrame:
    """Observations to beliefs. Each group named in ``caps`` is carried forward within a
    stay for at most that many hours (``None`` = no limit) and, when ``flags`` is set, gets
    a ``<feature>_measured`` column that is 1 when the hour had a reading of its own.
    Lookback rows seed the carry and are then dropped."""
    unknown = set(caps) - set(groups)
    if unknown:
        raise ValueError(f"carry_forward_hours names unknown groups: {sorted(unknown)}")
    df = hourly.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    carried = {g: [c for c in cols if c in df.columns] for g, cols in groups.items() if g in caps}
    flag_cols = [c for cols in carried.values() for c in cols] if flags else []
    flagged = df[flag_cols].notna().astype(np.int8).add_suffix(observations.MEASURED_SUFFIX)
    by_stay = df.groupby("stay_id", sort=False)
    for group, cols in carried.items():
        limit = caps[group]
        df[cols] = by_stay[cols].ffill(limit=None if limit is None else int(limit))
    df = pd.concat([df, flagged], axis=1)
    ordered: list[str] = []
    for group, cols in groups.items():
        cols = [c for c in cols if c in df.columns]
        ordered += cols
        if flags and group in carried:
            ordered += [c + observations.MEASURED_SUFFIX for c in cols]
    df = df[df[observations.IN_TRAJECTORY]]
    return df[observations.KEY_COLUMNS + ordered].reset_index(drop=True).copy()   # one block, not 200


def select_features(df: pd.DataFrame, features: list[str] | None, flags: bool) -> pd.DataFrame:
    """Keep the listed features (and their flags when present). ``None`` keeps everything."""
    if features is None:
        return df
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"state.features not in the hourly file: {missing}")
    keep = set(features)
    if flags:
        keep |= {f + observations.MEASURED_SUFFIX for f in features}
    cols = [c for c in df.columns if c in keep]   # file order, flags interleaved per group
    return df[observations.KEY_COLUMNS + cols]


# --- actions ------------------------------------------------------------------------

def compose_actions(hourly_doses: pd.DataFrame, acfg: dict[str, Any]) -> pd.DataFrame:
    """The variant's two continuous doses, each the sum of the hourly signals it names."""
    out = hourly_doses[observations.KEY_COLUMNS].copy()
    for name, col in (("vaso", schema.VASO_RAW), ("fluid", schema.FLUID_RAW)):
        sources = list(acfg[name]["source"])
        missing = [s for s in sources if s not in hourly_doses.columns]
        if missing:
            raise ValueError(f"actions.{name}.source not in the hourly file: {missing}")
        out[col] = hourly_doses[sources].sum(axis=1).astype(float)
    return out


def fit_bins(df: pd.DataFrame, vcfg: dict[str, Any]) -> dict[str, Any]:
    """Quantile edges of the non-zero composed doses. ``df`` should be the training rows."""
    n_vaso = int(vcfg["actions"]["vaso"]["bins"])
    n_fluid = int(vcfg["actions"]["fluid"]["bins"])
    assert (n_vaso, n_fluid) == (schema.N_VASO_BINS, schema.N_FLUID_BINS), "bins must match schema.py"
    edges = {}
    for col, n in ((schema.VASO_RAW, n_vaso), (schema.FLUID_RAW, n_fluid)):
        nonzero = df.loc[df[col] > 0, col].to_numpy()
        qs = np.arange(1, n - 1) / (n - 1)
        edges[col] = np.quantile(nonzero, qs).tolist() if len(nonzero) else []
    return {"edges": edges, "n_rows": int(len(df)), "n_bins": {"vaso": n_vaso, "fluid": n_fluid}}


def _bin(values: pd.Series, edges: list[float]) -> np.ndarray:
    x = values.to_numpy(dtype=float)
    out = 1 + np.digitize(x, edges, right=True)   # 1 for (0, e1], ..., n-1 for > e_last
    return np.where(x > 0, out, 0).astype(np.int8)


def apply_bins(df: pd.DataFrame, bins: dict[str, Any]) -> pd.DataFrame:
    df = df.copy()
    df[schema.VASO_BIN] = _bin(df[schema.VASO_RAW], bins["edges"][schema.VASO_RAW])
    df[schema.FLUID_BIN] = _bin(df[schema.FLUID_RAW], bins["edges"][schema.FLUID_RAW])
    df[schema.ACTION] = (df[schema.VASO_BIN].astype(np.int16) * bins["n_bins"]["fluid"]
                         + df[schema.FLUID_BIN]).astype(np.int8)
    return df


def read_bins(mode: paths.Mode, variant_name: str = "default") -> dict[str, Any]:
    return json.loads((paths.variant_dir(mode, variant_name) / BIN_EDGES_FILE).read_text())


# --- step ---------------------------------------------------------------------------

def aggregate_steps(st: pd.DataFrame, ac: pd.DataFrame, step_hours: int, state_rule: str,
                    dose_rules: dict[str, str]) -> pd.DataFrame:
    """One row per stay-step. ``state_rule`` picks the step's state (first | mean | last
    hour); flags are 1 when measured anywhere in the step; each dose follows its rule
    (sum | max | mean). Step 1 is the identity."""
    if state_rule not in STATE_AGGREGATES:
        raise ValueError(f"state.aggregate must be one of {STATE_AGGREGATES}, got {state_rule!r}")
    bad = {k: v for k, v in dose_rules.items() if v not in DOSE_AGGREGATES}
    if bad:
        raise ValueError(f"action aggregate must be one of {DOSE_AGGREGATES}, got {bad}")
    keys = observations.KEY_COLUMNS
    df = st.merge(ac[keys + DOSE_COLUMNS], on=keys, how="left")
    assert len(df) == len(st) and df[DOSE_COLUMNS].notna().all().all(), "doses must cover every state row"
    df = df.sort_values([schema.STAY_ID, schema.HOUR]).reset_index(drop=True)
    if step_hours == 1:
        return df.drop(columns=["hour_start"])

    df["_step"] = df[schema.HOUR] // step_hours
    gkeys = [schema.STAY_ID, "_step"]
    grp = df.groupby(gkeys, sort=True)
    state_cols = [c for c in st.columns if c not in keys]
    flag_cols = [c for c in state_cols if c.endswith(observations.MEASURED_SUFFIX)]
    value_cols = [c for c in state_cols if c not in flag_cols]

    parts = [grp.head(1).set_index(gkeys)[[schema.SUBJECT_ID, schema.HOUR]]]
    if state_rule == "first":
        parts.append(grp.head(1).set_index(gkeys)[value_cols])
    elif state_rule == "last":
        parts.append(grp.tail(1).set_index(gkeys)[value_cols])
    else:
        parts.append(grp[value_cols].mean())
    if flag_cols:
        parts.append(grp[flag_cols].max())
    parts.append(grp.agg({schema.VASO_RAW: dose_rules["vaso"], schema.FLUID_RAW: dose_rules["fluid"]}))

    out = pd.concat(parts, axis=1).reset_index().drop(columns="_step")
    out = out[[schema.SUBJECT_ID, schema.STAY_ID, schema.HOUR] + state_cols + DOSE_COLUMNS]
    return out.sort_values([schema.STAY_ID, schema.HOUR]).reset_index(drop=True)
