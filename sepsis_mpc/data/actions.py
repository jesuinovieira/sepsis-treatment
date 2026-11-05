"""Hourly dose signals, and the bins a variant applies to its composed actions.

Rows align one-to-one with the trajectory rows of the states grid. Per hour:

* ``vaso_dose``: the maximum norepinephrine-equivalent rate (mcg/kg/min) of any
  interval in mimic-code's ``norepinephrine_equivalent_dose`` overlapping the hour;
  0 when none.
* one column per fluid signal in ``actions.fluids.signals``: millilitres from
  ``inputevents`` with that ``ordercategoryname``, minus the excluded items. A record's
  amount is spread over the hours it overlaps in proportion to the overlap, so a
  one-minute bolus lands in one hour and an infusion over six hours is split.

Which signals compose an action is a variant choice (``variant.compose_actions``), so
every category is extracted and stored separately. Bins: level 0 is a zero dose; levels
1..n-1 are quantile bins of the non-zero doses. ``fit_bins`` computes the edges on the
rows it is given (the training split) and ``apply_bins`` adds ``vaso_bin``, ``fluid_bin``
and ``action = vaso_bin * n_fluid + fluid_bin``. Rationale: ``docs/data_choices.md`` C.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from sepsis_mpc import paths
from sepsis_mpc.data import build_db, schema, states

ACTIONS_FILE = "actions.parquet"
BIN_EDGES_FILE = "action_bins.json"
DOSE_COLUMNS = [schema.VASO_RAW, schema.FLUID_RAW]   # the composed pair every variant ends with
_SIGNAL_NAME = re.compile(r"[a-z][a-z0-9_]*")


def signal_columns(cfg: dict[str, Any]) -> list[str]:
    """Dose columns in the hourly file: the vasopressor rate then each fluid signal."""
    return [schema.VASO_RAW] + list(cfg["actions"]["fluids"]["signals"])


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


def build_actions(mode: paths.Mode, states_df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Hourly dose signals for the trajectory rows of ``states_df``, in the same order."""
    grid = states_df.loc[states_df[states.IN_TRAJECTORY], states.KEY_COLUMNS].reset_index(drop=True)
    con = duckdb.connect(str(build_db.db_path(mode)), read_only=True)
    try:
        con.register("grid", grid)
        vaso = _vaso(con)
        fluids = _fluids(con, cfg["actions"]["fluids"])
    finally:
        con.close()
    df = grid.merge(vaso, on=["stay_id", "hour"], how="left").merge(fluids, on=["stay_id", "hour"], how="left")
    cols = signal_columns(cfg)
    df[cols] = df[cols].fillna(0.0).astype(float)
    return df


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


def write_actions(mode: paths.Mode, df: pd.DataFrame) -> Path:
    """Hourly dose signals. Bins are fitted per variant in the tuples stage, which writes
    ``BIN_EDGES_FILE`` next to the variant's tuple file."""
    out = paths.processed_dir(mode) / ACTIONS_FILE
    df.to_parquet(out, index=False)
    return out


def read_actions(mode: paths.Mode) -> pd.DataFrame:
    return pd.read_parquet(paths.processed_dir(mode) / ACTIONS_FILE)


def read_bins(mode: paths.Mode, variant: str = "default") -> dict[str, Any]:
    return json.loads((paths.variant_dir(mode, variant) / BIN_EDGES_FILE).read_text())
