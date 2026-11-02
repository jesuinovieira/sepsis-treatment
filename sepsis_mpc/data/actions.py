"""Actions stage: vasopressor rate and IV fluid volume per stay-hour, binned 5 x 5.

Rows align one-to-one with the states grid (``states.KEY_COLUMNS``). Per hour:

* ``vaso_dose``: the maximum norepinephrine-equivalent rate (mcg/kg/min) of any
  interval in mimic-code's ``norepinephrine_equivalent_dose`` overlapping the hour;
  0 when none.
* ``fluid_volume``: millilitres of resuscitation fluid from ``inputevents``, selected
  by order category and item exclusions from the config (``actions.fluids``). A
  record's amount is spread over the hours it overlaps in proportion to the overlap,
  so a one-minute bolus lands in one hour and an infusion over six hours is split.

Bins: level 0 is a zero dose; levels 1..n-1 are quantile bins of the non-zero doses.
``fit_bins`` computes the edges on the rows it is given (the training split once the
split exists) and ``apply_bins`` adds ``vaso_bin``, ``fluid_bin`` and
``action = vaso_bin * n_fluid + fluid_bin``. Edges are written next to the parquet so
later runs reuse them unchanged. Rationale and alternatives: ``docs/data_choices.md`` C.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from sepsis_mpc import paths
from sepsis_mpc.data import build_db, schema, states

ACTIONS_FILE = "actions.parquet"
BIN_EDGES_FILE = "action_bins.json"
BLOOD_PRODUCTS_CATEGORY = "07-Blood Products"
DOSE_COLUMNS = [schema.VASO_RAW, schema.FLUID_RAW]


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
    categories = list(fcfg["order_categories"])
    if fcfg.get("include_blood_products", False):
        categories.append(BLOOD_PRODUCTS_CATEGORY)
    exclude = [int(i) for i in fcfg.get("exclude_items", [])] or [-1]
    con.register("fluid_categories", pd.DataFrame({"ordercategoryname": categories}))
    con.register("fluid_excluded", pd.DataFrame({"itemid": exclude}))
    return con.execute(f"""
        SELECT g.stay_id, g.hour,
               sum(i.amount * epoch(least(i.endtime, g.hour_start + INTERVAL '1' HOUR)
                                    - greatest(i.starttime, g.hour_start))
                            / greatest(epoch(i.endtime - i.starttime), 1)) AS {schema.FLUID_RAW}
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
    """Continuous doses per stay-hour, same rows and order as ``states_df``."""
    grid = states_df[states.KEY_COLUMNS].copy()
    con = duckdb.connect(str(build_db.db_path(mode)), read_only=True)
    try:
        con.register("grid", grid)
        vaso = _vaso(con)
        fluids = _fluids(con, cfg["actions"]["fluids"])
    finally:
        con.close()
    df = grid.merge(vaso, on=["stay_id", "hour"], how="left").merge(fluids, on=["stay_id", "hour"], how="left")
    df[DOSE_COLUMNS] = df[DOSE_COLUMNS].fillna(0.0).astype(float)
    return df


def fit_bins(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Quantile edges of the non-zero doses. ``df`` should be the training rows."""
    bcfg = cfg["actions"]["bins"]
    n_vaso, n_fluid = int(bcfg["n_vaso"]), int(bcfg["n_fluid"])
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


def write_actions(mode: paths.Mode, df: pd.DataFrame, bins: dict[str, Any]) -> tuple[Path, Path]:
    out = paths.processed_dir(mode)
    actions_path, bins_path = out / ACTIONS_FILE, out / BIN_EDGES_FILE
    df.to_parquet(actions_path, index=False)
    bins_path.write_text(json.dumps(bins, indent=2) + "\n")
    return actions_path, bins_path


def read_actions(mode: paths.Mode) -> pd.DataFrame:
    return pd.read_parquet(paths.processed_dir(mode) / ACTIONS_FILE)


def read_bins(mode: paths.Mode) -> dict[str, Any]:
    return json.loads((paths.processed_dir(mode) / BIN_EDGES_FILE).read_text())
