"""Real ICU sepsis care vs the simulator, to ground the patient model and the scripted clinician.

The same statistics are computed on MIMIC-IV and on the simulator's clinician logs:

    uv run python scripts/mimic/05_practice_stats.py --data sim     # first: the simulator side
    uv run python scripts/mimic/05_practice_stats.py --data demo    # MIMIC-IV demo

and the same in full mode on full MIMIC-IV (CLAUDE.md, data access rules).

Sections: cohort, charting (how often pressure and lactate are measured), ranges (values at
admission and over 48 h), vasopressor, fluid, decisions (how often treatment changes, how
irregularly), policy (what clinicians do in an hour, by pressure: the behaviour policy and its
randomness), responses (pressure change after a bolus or a dose increase), variation (by ICU
unit and era: groups of doctors), trajectories (hourly course) and outcomes (mortality by dose,
hypotension, fluid, lactate).

Output is aggregate only: counts, shares, and quantiles over at least MIN_N stays or events
(smaller groups are suppressed, histogram bins with fewer than MIN_N are left empty). Files go
to outputs/<mode>/practice/<cohort>/: stats.json, curves.json and figures (clinician.png, patient.png,
policy.png, trajectories.png, outcomes.png), with the simulator on the top row or as the blue
line. The simulator side is saved under outputs/sim/practice/; nothing per stay is saved for
MIMIC-IV.

Time 0 is ICU admission (the simulator's admission); the window is the first 48 h, the
simulator's decisions. Doses are norepinephrine equivalents in mcg/kg/min (the simulator's
unit), fluids in litres. MIMIC fluids are crystalloids, IV boluses and colloids charted in the
ICU (fluid given in the emergency department is not included). Responses to treatment are
associations in observational data, not causal effects; the simulator's are computed the same
way, so the two are comparable.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from sepsis import paths

H = 48  # hours of decisions
MIN_N = 10  # smallest group a statistic is reported for
VASO_EDGES = (0.0, 0.1, 0.25)  # the simulator's levels: none, low, medium, high
LEVELS = ("none", "low", "med", "high")
FLUID_SIGNALS = ["fluid_crystalloid", "fluid_bolus", "fluid_colloid"]
AGENTS = ["norepinephrine", "epinephrine", "vasopressin", "phenylephrine", "dopamine"]
QS = (0.1, 0.25, 0.5, 0.75, 0.9)
MAP_BINS = [-np.inf, 55, 60, 65, 70, 75, 85, np.inf]
MAP_LABELS = ["<55", "55-60", "60-65", "65-70", "70-75", "75-85", ">=85"]
KINDS = ["vaso_start", "vaso_up", "vaso_down", "vaso_stop", "bolus"]
COLORS = {"sim": "#2a78d6", "mimic": "#eb6834"}  # categorical slots 1 and 2

# Histogram panels: key -> (title, upper clip or None)
CLINICIAN_PANELS = {
    "vaso_max_dose": ("Largest vasopressor dose\n(mcg/kg/min)", 1.5),
    "dose_on_vaso_hourly": ("Dose while on vasopressor\n(hourly, mcg/kg/min)", 1.5),
    "vaso_hours_first_to_max": ("Hours from vasopressor\nstart to largest dose", None),
    "vaso_hours_between_increases_per_stay": (
        "Hours between dose\nincreases (per stay)",
        8,
    ),
    "vaso_increase_size": ("Size of a dose\nincrease (mcg/kg/min)", 0.3),
    "hours_between_decisions": ("Hours between\ntreatment decisions", 8),
    "fluid_litres_0_48h": ("Fluid in 48 h, all (L)", 12),
    "bolus_litres_0_48h": ("Fluid in 48 h, boluses (L)", 8),
    "fluid_litres_before_first_vaso": ("Fluid before first\nvasopressor (L)", 6),
    "bolus_size_litres": ("Bolus size (L)", 2),
    "map_on_vaso_per_stay_median": (
        "MAP on vasopressor\n(per-stay median, mmHg)",
        None,
    ),
}
PATIENT_PANELS = {
    "map_first": ("MAP at t = 0 (mmHg)", None),
    "map_min_first_6h": ("Lowest MAP, first 6 h", None),
    "lactate_first": ("First lactate (mmol/L)", 12),
    "lactate_max_48h": ("Highest lactate, 48 h", 15),
    "map_hours_below_65": ("Hours with MAP < 65", 48),
    "vaso_hours_on": ("Hours on vasopressor\n(of 48)", 48),
    "bolus_map_change": ("MAP change after\na bolus (mmHg)", None),
    "vaso_up_map_change_per_step": ("MAP change per +0.05\nvasopressor (mmHg)", None),
    "map_gap_after_low": ("Hours to next MAP\nafter MAP < 65", 2),
    "map_gap_after_normal": ("Hours to next MAP\nafter MAP >= 65", 2),
    "lactate_gap": ("Hours between\nlactates", 24),
    "antibiotic_first_hour": ("First antibiotic\n(hours from admission)", 24),
}


# ---------------------------------------------------------------- inputs, common format
@dataclass
class Data:
    """stays: stay_id, died (+ group columns) | vaso: stay_id, t0, t1, dose | fluid: stay_id,
    t0, t1, litres | abx: stay_id, t0 | readings: stay_id, t, feature, value | agents:
    stay_id, agent, t0, t1 | weight: stay_id -> kg. Times are hours since ICU admission."""

    stays: pd.DataFrame
    vaso: pd.DataFrame
    fluid: pd.DataFrame
    abx: pd.DataFrame
    readings: pd.DataFrame
    agents: pd.DataFrame = field(default_factory=pd.DataFrame)
    weight: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    groups: tuple[str, ...] = ()


def vaso_only(d: Data) -> Data:
    """Only the stays that get a vasopressor in the first 48 h (like every simulated patient)."""
    keep = clip(d.vaso[d.vaso["dose"] > 0])["stay_id"].unique()
    sub = {
        k: getattr(d, k)
        for k in ("stays", "vaso", "fluid", "abx", "readings", "agents")
    }
    sub = {k: x[x["stay_id"].isin(keep)] if len(x) else x for k, x in sub.items()}
    return Data(**sub, weight=d.weight[d.weight.index.isin(keep)], groups=d.groups)


def shock_only(d: Data) -> Data:
    """Septic shock (Sepsis-3): a vasopressor and a lactate above 2 mmol/L in the first 24 h,
    outside the cardiac surgery unit (CVICU), whose stays meet Sepsis-3 mostly through
    preventive antibiotics and post-operative vasopressors."""
    vaso24 = clip(d.vaso[d.vaso["dose"] > 0], 0, 24)["stay_id"].unique()
    r = d.readings
    lac = r[
        (r["feature"] == "lactate") & (r["t"] >= -6) & (r["t"] < 24) & (r["value"] > 2)
    ]
    cardiac = d.stays.loc[
        d.stays["careunit"].astype(str).str.contains("CVICU"), "stay_id"
    ]
    keep = np.setdiff1d(np.intersect1d(vaso24, lac["stay_id"].unique()), cardiac)
    sub = {
        k: getattr(d, k)
        for k in ("stays", "vaso", "fluid", "abx", "readings", "agents")
    }
    sub = {
        k: x[x["stay_id"].isin(keep)].copy() if len(x) else x for k, x in sub.items()
    }
    # Clock: t = 0 at the first vasopressor (shock recognised), as in the simulator, whose
    # patients start untreated in shock; ICU admission if one is already running
    onset = (
        clip(sub["vaso"][sub["vaso"]["dose"] > 0], 0, 24).groupby("stay_id")["a"].min()
    )
    for k, cols in (("vaso", ("t0", "t1")), ("fluid", ("t0", "t1")), ("abx", ("t0",))):
        for c in cols:
            sub[k][c] = sub[k][c] - sub[k]["stay_id"].map(onset)
    sub["readings"]["t"] = sub["readings"]["t"] - sub["readings"]["stay_id"].map(onset)
    if len(sub["agents"]):
        for c in ("t0", "t1"):
            sub["agents"][c] = sub["agents"][c] - sub["agents"]["stay_id"].map(onset)
    return Data(**sub, weight=d.weight[d.weight.index.isin(keep)], groups=d.groups)


def from_mimic(mode: paths.Mode) -> Data:
    import duckdb

    from sepsis.data import build_db, cohort, facts

    co = cohort.read_cohort(mode)[
        ["stay_id", "subject_id", "icu_intime", "died_in_hospital"]
    ]
    con = duckdb.connect(str(build_db.db_path(mode)), read_only=True)
    con.register("ids", co[["stay_id", "subject_id"]])
    grp = con.execute("""
        SELECT ids.stay_id, i.first_careunit AS careunit, p.anchor_year_group AS era
        FROM ids
        LEFT JOIN mimiciv_icu.icustays i ON i.stay_id = ids.stay_id
        LEFT JOIN mimiciv_hosp.patients p ON p.subject_id = ids.subject_id
    """).df()
    con.close()
    co = co.merge(grp, on="stay_id", how="left")
    intime = co.set_index("stay_id")["icu_intime"]

    def hours(df: pd.DataFrame, col: str) -> pd.Series:
        return (df[col] - df["stay_id"].map(intime)).dt.total_seconds() / 3600

    # Read only the rows used, so the full data fits in memory
    folder = paths.processed_dir(mode)
    agent_signals = [f"vaso_{a}" for a in AGENTS]
    signals = [
        "vaso_dose",
        "antibiotic_active",
        "weight",
        *FLUID_SIGNALS,
        *agent_signals,
    ]
    iv = pd.read_parquet(
        folder / facts.INTERVALS_FILE,
        columns=["stay_id", "signal", "starttime", "endtime", "value"],
        filters=[("signal", "in", signals)],
    )
    iv = iv[iv["stay_id"].isin(intime.index)].copy()
    iv["t0"], iv["t1"] = hours(iv, "starttime"), hours(iv, "endtime")
    vaso = iv[iv["signal"] == "vaso_dose"].rename(columns={"value": "dose"})
    fluid = iv[iv["signal"].isin(FLUID_SIGNALS)].assign(
        litres=lambda d: d["value"] / 1000
    )
    abx = iv[iv["signal"] == "antibiotic_active"]
    agents = iv[iv["signal"].isin(agent_signals) & (iv["value"] > 0)].assign(
        agent=lambda d: d["signal"].str.removeprefix("vaso_")
    )
    weight = (
        iv[iv["signal"] == "weight"]
        .sort_values("t0")
        .groupby("stay_id")["value"]
        .first()
    )

    rd = pd.read_parquet(
        folder / facts.READINGS_FILE,
        columns=["stay_id", "charttime", "feature", "value"],
        filters=[("feature", "in", ["mbp", "lactate", "urine_output"])],
    )
    rd = rd[rd["stay_id"].isin(intime.index)].copy()
    rd["t"] = hours(rd, "charttime")
    rd["feature"] = rd["feature"].replace({"mbp": "map"})

    stays = co.rename(columns={"died_in_hospital": "died"})
    return Data(
        stays=stays[["stay_id", "died", "careunit", "era"]],
        vaso=vaso[["stay_id", "t0", "t1", "dose"]],
        fluid=fluid[["stay_id", "t0", "t1", "litres"]],
        abx=abx[["stay_id", "t0"]],
        readings=rd[["stay_id", "t", "feature", "value"]],
        agents=agents[["stay_id", "agent", "t0", "t1"]],
        weight=weight,
        groups=("careunit", "era"),
    )


def from_sim(eps: float) -> Data:
    """Clinician logs on seed 0's training patients (eps 0.2: the cached logs FQI learns from)."""
    from sepsis.evaluation import harness
    from sepsis.sim import binning, model, sim

    cfg = harness.load_config("baseline")["data"]
    data = harness.load_data(0, cfg)
    patients = data.train
    if eps == cfg["clinician_eps"]:
        log = data.logs
    else:
        log = sim.simulate(
            patients,
            sim.Clinician(eps=eps),
            seed=harness.STREAMS["logs"],
            **data.horizon,
        )
    T = model.TICK
    n, ticks = log.vaso_rate.shape

    rows = []
    for i in range(n):
        r = log.vaso_rate[i]
        cut = np.flatnonzero(np.diff(r) != 0) + 1
        for s, e in zip(np.r_[0, cut], np.r_[cut, ticks], strict=True):
            if r[s] > 0:
                rows.append((i, s * T, e * T, float(r[s])))
    vaso = pd.DataFrame(rows, columns=["stay_id", "t0", "t1", "dose"])

    pi, pt = np.nonzero(binning._bolus_starts(log.fluid_rate))
    fluid = pd.DataFrame(
        {
            "stay_id": pi,
            "t0": pt * T,
            "t1": pt * T + model.BOLUS_TICKS * T,
            "litres": model.BOLUS_VOLUME,
        }
    )
    abx = pd.DataFrame({"stay_id": np.arange(n), "t0": patients["theta"]["t_abx"]})
    reads = []
    for feat, obs in (("map", log.map_obs), ("lactate", log.lact_obs)):
        ri, rt = np.nonzero(~np.isnan(obs))
        reads.append(
            pd.DataFrame(
                {"stay_id": ri, "t": rt * T, "feature": feat, "value": obs[ri, rt]}
            )
        )
    stays = pd.DataFrame(
        {"stay_id": np.arange(n), "died": model.mortality(log.final_damage)}
    )
    return Data(stays, vaso, fluid, abx, pd.concat(reads, ignore_index=True))


# ---------------------------------------------------------------- helpers
def quant(x) -> dict:
    x = pd.Series(x).dropna()
    if len(x) < MIN_N:
        return {"n": int(len(x)), "suppressed": True}
    return {
        "n": int(len(x)),
        **{f"p{int(q * 100)}": round(float(x.quantile(q)), 3) for q in QS},
    }


def share(mask) -> dict:
    mask = pd.Series(mask).dropna().astype(bool)
    if len(mask) < MIN_N:
        return {"n": int(len(mask)), "suppressed": True}
    return {"n": int(len(mask)), "share": round(float(mask.mean()), 3)}


def mean_or_none(x) -> float | None:
    x = pd.Series(x).dropna()
    return round(float(x.mean()), 3) if len(x) >= MIN_N else None


def clip(df: pd.DataFrame, lo: float = 0.0, hi: float = H) -> pd.DataFrame:
    df = df[(df["t1"] > lo) & (df["t0"] < hi)].copy()
    df["a"], df["b"] = df["t0"].clip(lo, hi), df["t1"].clip(lo, hi)
    return df


def prorated(fluid: pd.DataFrame, lo, hi) -> pd.Series:
    """Litres given in [lo, hi) per stay; a record's volume is spread evenly over its duration.

    `hi` may be a Series indexed by stay_id (a different end per stay)."""
    if isinstance(hi, pd.Series):
        f = fluid[fluid["stay_id"].isin(hi.index)].copy()
        f["hi"] = f["stay_id"].map(hi)
    else:
        f = fluid.assign(hi=hi)
    f = f[(f["t1"] > lo) & (f["t0"] < f["hi"])].copy()
    a, b = f["t0"].clip(lower=lo), np.minimum(f["t1"], f["hi"])
    dur = (f["t1"] - f["t0"]).to_numpy()
    frac = np.where(dur > 0, (b - a).to_numpy() / np.where(dur > 0, dur, 1), 1.0)
    return (f["litres"] * frac).groupby(f["stay_id"]).sum()


def _asof(
    events: pd.DataFrame, stay_ids, at, direction: str, tolerance=None
) -> pd.DataFrame:
    """For each (stay, time) query, the nearest row of `events` (columns stay_id, t, ...)."""
    q = pd.DataFrame(
        {"stay_id": np.asarray(stay_ids, np.int64), "t": np.asarray(at, float)}
    )
    q["_i"] = np.arange(len(q))
    ev = events.assign(
        stay_id=events["stay_id"].astype(np.int64), _t=events["t"].astype(float)
    )
    ev["t"] = ev["t"].astype(float)
    out = pd.merge_asof(
        q.sort_values("t"),
        ev.sort_values("t"),
        on="t",
        by="stay_id",
        direction=direction,
        tolerance=tolerance,
    )
    return out.sort_values("_i").reset_index(drop=True)


def last_reading(m: pd.DataFrame, stay_ids, at, window: float = 1.0) -> np.ndarray:
    """Last reading in [at - window, at] for each (stay, time); NaN if none."""
    out = _asof(m[["stay_id", "t", "value"]], stay_ids, at, "backward", window)
    return out["value"].to_numpy(float)


def first_reading(m: pd.DataFrame, stay_ids, at, window: float = 1.0) -> np.ndarray:
    """First reading in [at, at + window] for each (stay, time); NaN if none."""
    out = _asof(m[["stay_id", "t", "value"]], stay_ids, at, "forward", window)
    return out["value"].to_numpy(float)


def any_event(ev: pd.DataFrame, stay_ids, lo, hi) -> np.ndarray:
    """Whether `ev` (stay_id, t) has an event in [lo, hi] for each (stay, lo, hi)."""
    out = _asof(ev[["stay_id", "t"]], stay_ids, lo, "forward")
    return (out["_t"].to_numpy(float) <= np.asarray(hi, float)) & out[
        "_t"
    ].notna().to_numpy()


def dose_at(vaso: pd.DataFrame, stay_ids, at) -> np.ndarray:
    """Vasopressor dose running at each (stay, time); 0 if none."""
    v = vaso.rename(columns={"t0": "t"})[["stay_id", "t", "t1", "dose"]]
    out = _asof(v, stay_ids, at, "backward")
    running = out["t"].to_numpy(float) < out["t1"].to_numpy(float)
    return np.nan_to_num(np.where(running, out["dose"].to_numpy(float), 0.0))


def binned(x: pd.Series, y: pd.Series, bins, labels) -> dict:
    """Mean of y in each bin of x, with counts; None where fewer than MIN_N."""
    b = pd.cut(x, bins, labels=labels, right=False)
    g = pd.Series(np.asarray(y, float), index=x.index).groupby(b, observed=False)
    n, mean = g.size(), g.mean()
    return {
        "x": list(labels),
        "n": [int(n[k]) for k in labels],
        "y": [round(float(mean[k]), 3) if n[k] >= MIN_N else None for k in labels],
    }


def band(values_by_h: pd.Series, hours: list[int]) -> dict:
    """Median and quartiles of values indexed by hour; None where fewer than MIN_N."""
    g = values_by_h.groupby(level=0)
    n = g.size().reindex(hours, fill_value=0)
    out: dict = {"x": hours}
    for k, p in (("p25", 0.25), ("p50", 0.5), ("p75", 0.75)):
        s = g.quantile(p).reindex(hours)
        out[k] = [round(float(s[h]), 3) if n[h] >= MIN_N else None for h in hours]
    return out


# ---------------------------------------------------------------- statistics
def compute(d: Data) -> tuple[dict, dict[str, np.ndarray], dict]:
    """Aggregate statistics (S), values behind the histograms (D), curves (C)."""
    ids = pd.Series(d.stays["stay_id"].astype(np.int64).to_numpy())
    S: dict = {k: {} for k in ("cohort", "charting", "ranges", "vasopressor", "fluid")}
    S |= {k: {} for k in ("decisions", "policy", "responses", "variation", "outcomes")}
    S["actions"] = {}
    D: dict[str, np.ndarray] = {}
    C: dict = {"policy": {}, "trajectories": {}, "outcomes": {}}

    def q(section: str, key: str, x) -> None:
        x = pd.Series(x).dropna().astype(float)
        S[section][key], D[key] = quant(x), x.to_numpy()

    per = pd.DataFrame(index=pd.Index(ids, name="stay_id"))
    per["died"] = d.stays.set_index("stay_id")["died"].reindex(per.index).astype(float)

    # ---- vasopressor segments and treatment events
    vpos = d.vaso[d.vaso["dose"] > 0]
    v = clip(vpos).sort_values(["stay_id", "t0"]).reset_index(drop=True)
    on = pd.Index(v["stay_id"].unique())
    first = v.groupby("stay_id")["a"].min()
    hours_on = (v["b"] - v["a"]).groupby(v["stay_id"]).sum()
    prev_end = v.groupby("stay_id")["t1"].shift()
    prev_dose = v.groupby("stay_id")["dose"].shift()
    v["step"] = np.where((v["t0"] - prev_end) <= 0.25, v["dose"] - prev_dose, np.nan)
    inc = v[v["step"] > 0.005]
    nxt = v.groupby("stay_id")["t0"].shift(-1)
    stops = (nxt.isna() | (nxt - v["t1"] > 0.25)) & (v["t1"] < H)
    fw = clip(d.fluid)
    bolus = fw[(fw["litres"] >= 0.25) & ((fw["t1"] - fw["t0"]) <= 1.0)]
    ev = pd.concat(
        [
            v.loc[v["step"].isna() & (v["t0"] >= 0), ["stay_id", "t0"]].assign(
                kind="vaso_start"
            ),
            inc[["stay_id", "t0"]].assign(kind="vaso_up"),
            v.loc[v["step"] < -0.005, ["stay_id", "t0"]].assign(kind="vaso_down"),
            v.loc[stops, ["stay_id", "t1"]]
            .rename(columns={"t1": "t0"})
            .assign(kind="vaso_stop"),
            bolus.loc[bolus["t0"] >= 0, ["stay_id", "t0"]].assign(kind="bolus"),
        ],
        ignore_index=True,
    ).rename(columns={"t0": "t"})
    ev = ev[(ev["t"] >= 0) & (ev["t"] < H)].sort_values(["stay_id", "t"])
    vaso_ev, bolus_ev = ev[ev["kind"] != "bolus"], ev[ev["kind"] == "bolus"]

    m = d.readings[d.readings["feature"] == "map"].sort_values(["stay_id", "t"])
    mw = m[(m["t"] >= 0) & (m["t"] < H)].copy()
    lac_all = d.readings[d.readings["feature"] == "lactate"].sort_values(
        ["stay_id", "t"]
    )
    lac = lac_all[(lac_all["t"] >= 0) & (lac_all["t"] < H)].copy()

    # ---- cohort
    S["cohort"] = {
        "stays": int(len(ids)),
        "mortality_mean": round(float(per["died"].mean()), 3),
        "vaso_any": share(ids.isin(on)),
        "mortality_vaso_stays": mean_or_none(per.loc[per.index.isin(on), "died"]),
        "mortality_no_vaso_stays": mean_or_none(per.loc[~per.index.isin(on), "died"]),
    }

    # ---- charting: how often pressure and lactate are measured
    gap_next = mw.groupby("stay_id")["t"].shift(-1) - mw["t"]
    q("charting", "map_gap_hours", gap_next)
    q("charting", "map_gap_after_low", gap_next[mw["value"] < 65])
    q("charting", "map_gap_after_normal", gap_next[mw["value"] >= 65])
    q(
        "charting",
        "map_per_stay_48h",
        mw.groupby("stay_id").size().reindex(ids, fill_value=0),
    )
    lgap = lac.groupby("stay_id")["t"].shift(-1) - lac["t"]
    q("charting", "lactate_gap", lgap)
    q("charting", "lactate_gap_after_high", lgap[lac["value"] > 2])
    q("charting", "lactate_gap_after_normal", lgap[lac["value"] <= 2])
    q(
        "charting",
        "lactate_per_stay_48h",
        lac.groupby("stay_id").size().reindex(ids, fill_value=0),
    )
    early = lac_all[(lac_all["t"] >= -6) & (lac_all["t"] < 6)]
    S["charting"]["lactate_within_6h_of_admission"] = share(
        ids.isin(early["stay_id"].unique())
    )
    S["charting"]["lactate_none_in_48h"] = share(~ids.isin(lac["stay_id"].unique()))

    # ---- ranges: values at admission and over 48 h
    # MAP at t = 0: the last reading in the hour before, else the first in the hour after
    at0 = last_reading(m, ids, np.zeros(len(ids)), 1.0)
    at0 = np.where(np.isnan(at0), first_reading(m, ids, np.zeros(len(ids)), 1.0), at0)
    q("ranges", "map_first", at0)
    q("ranges", "map_min_first_6h", mw[mw["t"] < 6].groupby("stay_id")["value"].min())
    q("ranges", "map_all_readings_48h", mw["value"])
    q("ranges", "lactate_first", early.groupby("stay_id")["value"].first())
    lmax = lac.groupby("stay_id")["value"].max()
    q("ranges", "lactate_max_48h", lmax)
    q("ranges", "lactate_all_readings_48h", lac["value"])
    q("ranges", "antibiotic_first_hour", d.abx.groupby("stay_id")["t0"].min())
    rd = d.readings
    urine = rd[(rd["feature"] == "urine_output") & (rd["t"] >= 0) & (rd["t"] < 24)]
    if len(urine) and len(d.weight):
        kg = d.weight.reindex(urine["stay_id"].unique())
        u = urine.groupby("stay_id")["value"].sum() / 24 / kg
        q("ranges", "urine_ml_per_kg_h_0_24h", u.replace([np.inf, -np.inf], np.nan))

    # ---- vasopressor
    vmax = v.groupby("stay_id")["dose"].max()
    q("vasopressor", "vaso_first_hour", first)
    q("vasopressor", "vaso_max_dose", vmax)
    q("vasopressor", "vaso_hours_on", hours_on)
    q("vasopressor", "vaso_increase_size", inc["step"])
    q("vasopressor", "vaso_decrease_size", -v.loc[v["step"] < -0.005, "step"])
    rate = inc.groupby("stay_id").size().reindex(on, fill_value=0) / hours_on.reindex(
        on
    )
    q("vasopressor", "vaso_increases_per_hour_on", rate)
    inc_gap = inc.groupby("stay_id")["t0"].diff().groupby(inc["stay_id"]).median()
    q("vasopressor", "vaso_hours_between_increases_per_stay", inc_gap)
    tmax = v.loc[v.groupby("stay_id")["dose"].idxmax()].set_index("stay_id")["a"]
    q("vasopressor", "vaso_hours_first_to_max", tmax - first.reindex(tmax.index))
    on_ids = np.asarray(on, np.int64)
    for hour in (24.0, 47.9):
        running = dose_at(vpos, on_ids, np.full(len(on_ids), hour)) > 0
        S["vasopressor"][f"still_on_at_{int(hour)}h"] = share(running)
    if len(d.agents) and len(on) >= MIN_N:
        ag = clip(d.agents)
        S["vasopressor"]["agent_share_of_vaso_stays"] = {
            a: round(
                float(on.isin(ag.loc[ag["agent"] == a, "stay_id"].unique()).mean()), 3
            )
            for a in AGENTS
        }

    # ---- fluid
    f48 = prorated(d.fluid, 0, H).reindex(ids, fill_value=0)
    q("fluid", "fluid_litres_0_6h", prorated(d.fluid, 0, 6).reindex(ids, fill_value=0))
    q(
        "fluid",
        "fluid_litres_0_24h",
        prorated(d.fluid, 0, 24).reindex(ids, fill_value=0),
    )
    q("fluid", "fluid_litres_0_48h", f48)
    q("fluid", "bolus_size_litres", bolus["litres"])
    bvol = bolus.groupby("stay_id")["litres"].sum().reindex(ids, fill_value=0)
    q("fluid", "bolus_litres_0_48h", bvol)
    q(
        "fluid",
        "boluses_per_stay_48h",
        bolus.groupby("stay_id").size().reindex(ids, fill_value=0),
    )
    # ICU fluid before the first vasopressor (from up to 24 h before t = 0)
    before = prorated(d.fluid, -24, first).reindex(first.index, fill_value=0)
    q("fluid", "fluid_litres_before_first_vaso", before)
    S["fluid"]["before_first_vaso_lt_1L"] = share(before < 1.0)
    S["fluid"]["before_first_vaso_ge_2L"] = share(before >= 2.0)
    S["fluid"]["vaso_running_at_admission"] = share(first < 0.25)

    # ---- decisions: visible treatment changes; changes within 5 minutes are one decision
    kinds = ev["kind"].value_counts(normalize=True)
    S["decisions"]["kind_shares"] = {k: round(float(x), 3) for k, x in kinds.items()}
    gap = ev.groupby("stay_id")["t"].diff()
    dec = ev[gap.isna() | (gap > 5 / 60)]
    dgap = dec.groupby("stay_id")["t"].diff().dropna()
    gap_stay = dec.loc[dgap.index, "stay_id"]
    q(
        "decisions",
        "decisions_per_stay_48h",
        dec.groupby("stay_id").size().reindex(ids, fill_value=0),
    )
    q("decisions", "hours_between_decisions", dgap)
    q(
        "decisions",
        "hours_between_decisions_per_stay_median",
        dgap.groupby(gap_stay).median(),
    )
    if len(dgap) >= MIN_N:
        S["decisions"]["gap_shares"] = {
            "lt_15min": round(float((dgap < 0.25).mean()), 3),
            "15min_1h": round(float(((dgap >= 0.25) & (dgap < 1)).mean()), 3),
            "1h_4h": round(float(((dgap >= 1) & (dgap < 4)).mean()), 3),
            "ge_4h": round(float((dgap >= 4).mean()), 3),
        }
    by_stay = dgap.groupby(gap_stay)
    q(
        "decisions",
        "gap_cv_per_stay",
        (by_stay.std() / by_stay.mean())[by_stay.size() >= 3],
    )

    # ---- policy: what is done in the hour after a pressure reading, by pressure
    grid = pd.DataFrame(
        {"stay_id": np.repeat(ids.to_numpy(), H), "h": np.tile(np.arange(H), len(ids))}
    )
    grid["map"] = last_reading(m, grid["stay_id"], grid["h"].astype(float))
    grid["dose"] = dose_at(vpos, grid["stay_id"], grid["h"].astype(float))
    grid["dose_mid"] = dose_at(vpos, grid["stay_id"], grid["h"] + 0.5)
    flags = (
        ev.assign(h=np.floor(ev["t"]).astype(int))
        .groupby(["stay_id", "h", "kind"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=KINDS, fill_value=0)
        .gt(0)
        .astype(float)
        .reset_index()
    )
    flags["stay_id"] = flags["stay_id"].astype(np.int64)
    grid = grid.merge(flags, on=["stay_id", "h"], how="left").fillna(
        dict.fromkeys(KINDS, 0.0)
    )
    g = grid[grid["map"].notna()]
    off, onv = g[g["dose"] <= 0], g[g["dose"] > 0]
    lower = ((onv["vaso_down"] + onv["vaso_stop"]) > 0).astype(float)
    act = (g[KINDS].sum(axis=1) > 0).astype(float)
    for name, (x, y) in {
        "off: start vasopressor": (off["map"], off["vaso_start"]),
        "off: bolus": (off["map"], off["bolus"]),
        "on: raise dose": (onv["map"], onv["vaso_up"]),
        "on: lower or stop": (onv["map"], lower),
        "on: bolus": (onv["map"], onv["bolus"]),
        "any action": (g["map"], act),
    }.items():
        C["policy"][name] = binned(x, y, MAP_BINS, MAP_LABELS)
    S["policy"] = {
        "stay_hours_with_map": int(len(g)),
        # how deterministic: acting against the protocol, or not acting when far below
        "lower_or_stop_when_map_lt_60_on_vaso": mean_or_none(lower[onv["map"] < 60]),
        "raise_when_map_ge_85_on_vaso": mean_or_none(onv["vaso_up"][onv["map"] >= 85]),
        "no_action_when_map_lt_55": mean_or_none(1 - act[g["map"] < 55]),
        "start_when_map_lt_60_off_vaso": mean_or_none(
            off["vaso_start"][off["map"] < 60]
        ),
        "curves": C["policy"],
    }
    D["dose_on_vaso_hourly"] = grid.loc[grid["dose_mid"] > 0, "dose_mid"].to_numpy(
        float
    )
    S["ranges"]["dose_on_vaso_hourly"] = quant(D["dose_on_vaso_hourly"])

    # ---- responses: pressure change after a bolus or a dose increase, nothing else changing
    b = bolus_ev
    pre = last_reading(m, b["stay_id"], b["t"], 1.0)
    post = first_reading(m, b["stay_id"], b["t"] + 0.5, 1.0)
    clean = ~any_event(vaso_ev, b["stay_id"], b["t"] - 0.5, b["t"] + 1.5)
    clean &= ~any_event(bolus_ev, b["stay_id"], b["t"] + 1e-6, b["t"] + 1.5)
    dmap = pd.Series(post - pre)[clean].dropna()
    q("responses", "bolus_map_change", dmap)
    S["responses"]["bolus_map_change_ge_3"] = share(dmap >= 3)
    u = inc.rename(columns={"t0": "t"})
    pre = last_reading(m, u["stay_id"], u["t"], 1.0)
    post = first_reading(m, u["stay_id"], u["t"] + 0.25, 1.0)
    clean = ~any_event(vaso_ev, u["stay_id"], u["t"] + 1e-6, u["t"] + 1.25)
    clean &= ~any_event(bolus_ev, u["stay_id"], u["t"] - 0.5, u["t"] + 1.25)
    du = pd.Series(post - pre)[clean]
    q("responses", "vaso_up_map_change", du)
    q(
        "responses",
        "vaso_up_map_change_per_step",
        du * 0.05 / u["step"].to_numpy()[clean],
    )

    # ---- per-stay table: variation between groups, and outcomes
    per["on_vaso"] = per.index.isin(on).astype(float)
    per["max_dose"] = vmax.reindex(per.index).fillna(0.0)
    nxt_t = mw.groupby("stay_id")["t"].shift(-1).fillna(H)
    dur = np.minimum(np.minimum(nxt_t, mw["t"] + 1.0), H) - mw["t"]
    below = dur.where(mw["value"] < 65, 0).groupby(mw["stay_id"]).sum()
    per["hours_below_65"] = below.reindex(per.index).fillna(0.0)
    q("ranges", "map_hours_below_65", per["hours_below_65"])
    per["fluid_48h"] = f48.to_numpy()
    per["fluid_before_vaso"] = before.reindex(per.index)
    per["inc_gap"] = inc_gap.reindex(per.index)
    on_now = dose_at(vpos, mw["stay_id"], mw["t"]) > 0
    map_on = mw[on_now].groupby("stay_id")["value"].median()
    q("vasopressor", "map_on_vaso_per_stay_median", map_on)
    per["map_on_vaso"] = map_on.reindex(per.index)
    per["lactate_max"] = lmax.reindex(per.index)

    def med(x: pd.Series) -> float | None:
        x = x.dropna()
        return round(float(x.median()), 3) if len(x) >= MIN_N else None

    for col in d.groups:
        per[col] = d.stays.set_index("stay_id")[col].reindex(per.index).astype(str)
        out = {}
        for name, sub in per.groupby(col):
            if len(sub) < MIN_N:
                continue
            vs = sub[sub["on_vaso"] > 0]
            out[str(name)] = {
                "stays": int(len(sub)),
                "mortality": round(float(sub["died"].mean()), 3),
                "vaso_any": round(float(sub["on_vaso"].mean()), 3),
                "max_dose_median": med(vs["max_dose"]),
                "fluid_48h_median": med(sub["fluid_48h"]),
                "fluid_before_vaso_median": med(vs["fluid_before_vaso"]),
                "hours_between_increases_median": med(vs["inc_gap"]),
                "map_on_vaso_median": med(vs["map_on_vaso"]),
                "hours_below_65_median": med(sub["hours_below_65"]),
            }
        S["variation"][col] = out
    S["variation"]["between_stays"] = {
        "map_on_vaso": quant(per["map_on_vaso"]),
        "hours_between_increases": quant(per["inc_gap"]),
        "fluid_before_vaso": quant(per["fluid_before_vaso"]),
        "max_dose_vaso_stays": quant(per.loc[per["on_vaso"] > 0, "max_dose"]),
    }

    # ---- outcomes: mortality by exposure (associations, confounded by severity)
    inf = np.inf
    for name, (x, bins, labels) in {
        "largest dose": (
            per["max_dose"],
            [-inf, 1e-6, 0.1, 0.25, 0.5, inf],
            ["none", "<=0.1", "0.1-0.25", "0.25-0.5", ">0.5"],
        ),
        "hours MAP < 65": (
            per["hours_below_65"],
            [0, 2, 6, 12, inf],
            ["<2", "2-6", "6-12", ">=12"],
        ),
        "fluid in 48 h (L)": (
            per["fluid_48h"],
            [0, 2, 4, 6, inf],
            ["<2", "2-4", "4-6", ">=6"],
        ),
        "highest lactate": (
            per["lactate_max"],
            [0, 2, 4, 8, inf],
            ["<2", "2-4", "4-8", ">=8"],
        ),
    }.items():
        C["outcomes"][name] = binned(x, per["died"], bins, labels)
    S["outcomes"] = C["outcomes"]

    # ---- trajectories: hourly course over the 48 h
    hrs = list(range(H))
    hourly_map = (
        mw.assign(h=np.floor(mw["t"]).astype(int))
        .groupby(["h", "stay_id"])["value"]
        .mean()
    )
    C["trajectories"]["MAP (mmHg)"] = band(hourly_map.droplevel(1), hrs)
    on_share = [mean_or_none(grid.loc[grid["h"] == h, "dose_mid"] > 0) for h in hrs]
    C["trajectories"]["share on vasopressor"] = {"x": hrs, "p50": on_share}
    on_rows = grid[grid["dose_mid"] > 0].set_index("h")["dose_mid"]
    C["trajectories"]["dose when on (mcg/kg/min)"] = band(on_rows, hrs)
    ends = list(range(4, H + 1, 4))
    cum = pd.concat(
        {e: prorated(d.fluid, 0, e).reindex(ids, fill_value=0) for e in ends}
    )
    C["trajectories"]["cumulative fluid (L)"] = band(cum.droplevel(1), ends)
    hl = lac.assign(h=(np.floor(lac["t"] / 4) * 4).astype(int)).set_index("h")["value"]
    C["trajectories"]["lactate (mmol/L, 4-h bins)"] = band(hl, list(range(0, H, 4)))
    S["trajectories"] = C["trajectories"]

    # ---- actions: does a dose level show the dose changes? Windows that start with MAP below
    # 60 on vasopressor: does the dose rise in the window, and does its coded level rise?
    # Levels: the simulator's (none, <= 0.1, <= 0.25, higher) and AI-Clinician-style ones
    # (none, then quartiles of this data's nonzero window peaks)
    def level(d, edges):
        return np.digitize(d, np.add(edges, 1e-6), right=True)

    for hours in (1, 2, 4):
        k = int(H // hours)
        win = pd.DataFrame(
            {
                "stay_id": np.repeat(ids.to_numpy(), k),
                "ws": np.tile(np.arange(k) * float(hours), len(ids)),
            }
        )
        win["map"] = last_reading(m, win["stay_id"], win["ws"])
        win["now"] = dose_at(vpos, win["stay_id"], win["ws"])
        peaks = {}
        for j in range(k):
            c = clip(vpos, j * float(hours), (j + 1) * float(hours))
            for sid, dmax in c.groupby("stay_id")["dose"].max().items():
                peaks[(sid, j * float(hours))] = dmax
        win["peak"] = [
            peaks.get((a, b), 0.0)
            for a, b in zip(win["stay_id"], win["ws"], strict=True)
        ]
        nz = win.loc[win["peak"] > 0, "peak"]
        quart = (0.0, *np.quantile(nz, [0.25, 0.5, 0.75])) if len(nz) else VASO_EDGES
        sel = win[(win["map"] < 60) & (win["now"] > 0)]
        if len(sel) < MIN_N:
            S["actions"][f"{hours}h"] = {"n": int(len(sel)), "suppressed": True}
            continue
        S["actions"][f"{hours}h"] = {
            "windows": int(len(sel)),
            "dose_rises": round(float((sel["peak"] > sel["now"] + 1e-6).mean()), 3),
            "level_rises": round(
                float(
                    (
                        level(sel["peak"], VASO_EDGES) > level(sel["now"], VASO_EDGES)
                    ).mean()
                ),
                3,
            ),
            "quartile_level_rises": round(
                float((level(sel["peak"], quart) > level(sel["now"], quart)).mean()), 3
            ),
            "quartile_edges": [round(float(e), 3) for e in quart],
        }

    # ---- windows: how cleanly a fixed window keeps cause before effect (PR #6 review).
    # same_window_response: of windows with a MAP below 65, the share where a vasopressor
    # start or rise, or a bolus, follows that reading inside the window, so the window's one
    # action mixes the dose before the low reading with the one after it.
    # decision_first: of windows with a MAP reading and a treatment change, the share where
    # the change comes first. From hour 4, since hour 0 is the first vasopressor by design.
    S["windows"] = {}
    resp = ev[ev["kind"].isin(["vaso_start", "vaso_up", "bolus"])]

    def per_window(df: pd.DataFrame, hours: int, how: str) -> pd.Series:
        w = (df["t"] // hours).astype(int)
        return df.assign(w=w).groupby(["stay_id", "w"])["t"].agg(how)

    for hours in (1, 2, 4):
        low = per_window(mw[mw["value"] < 65], hours, "min")
        late = per_window(resp, hours, "max").reindex(low.index)
        r0 = per_window(mw[mw["t"] >= 4], hours, "min")
        e0 = per_window(ev[ev["t"] >= 4], hours, "min")
        both = r0.index.intersection(e0.index)
        S["windows"][f"{hours}h"] = {
            "same_window_response": share(late >= low),
            "decision_first": share(e0[both] < r0[both]),
        }
    return S, D, C


# ---------------------------------------------------------------- figures
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _clean(ax) -> None:
    ax.tick_params(labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def histograms(
    panels: dict, sim: dict, real: dict, labels, out: Path, overlap: bool
) -> None:
    """Simulator on the top row, MIMIC-IV below; one column per quantity, shared bins."""
    plt = _plt()
    cols = [*panels, *(["overlap_levels"] if overlap else [])]
    fig, axes = plt.subplots(2, len(cols), figsize=(2.3 * len(cols), 4.6), sharex="col")
    for c, key in enumerate(cols):
        both = np.r_[
            np.asarray(sim.get(key, []), float), np.asarray(real.get(key, []), float)
        ]
        both = both[np.isfinite(both)]
        for r, (src, dd) in enumerate((("sim", sim), ("mimic", real))):
            ax = axes[r, c]
            x = np.asarray(dd.get(key, []), float)
            x = x[np.isfinite(x)]
            if key == "overlap_levels":
                shares = [(x == i).mean() if len(x) >= MIN_N else 0 for i in range(4)]
                ax.bar(range(4), shares, color=COLORS[src], width=0.7)
                ax.set_xticks(range(4), LEVELS, fontsize=7)
                title = "Vasopressor in next 4 h\n(MAP < 60, on vasopressor)"
            elif len(both):
                title, hi = panels[key]
                lo = np.percentile(both, 1)
                top = hi if hi is not None else np.percentile(both, 99)
                start = (
                    0.0 if 0 <= lo < 0.2 * top else lo
                )  # zero-based unless far from 0
                top = max(top, start + 1e-3)
                edges = np.linspace(start, top, 31)
                counts, _ = np.histogram(np.clip(x, edges[0], edges[-1]), edges)
                counts = np.where(counts < MIN_N, 0, counts)  # no small cells
                if counts.sum():
                    ax.bar(
                        edges[:-1],
                        counts / counts.sum(),
                        width=np.diff(edges),
                        align="edge",
                        color=COLORS[src],
                        edgecolor="white",
                        linewidth=0.5,
                    )
                if len(x) >= MIN_N:
                    med = float(np.median(x))
                    ax.axvline(med, color="#333333", linewidth=1)
                    ax.text(
                        0.97,
                        0.95,
                        f"median {med:.3g}\nn {len(x)}",
                        transform=ax.transAxes,
                        ha="right",
                        va="top",
                        fontsize=7,
                        color="#333333",
                    )
            else:
                title = panels[key][0]
            if r == 0:
                ax.set_title(title, fontsize=8)
            ax.set_yticks([])
            _clean(ax)
            ax.spines["left"].set_visible(False)
    axes[0, 0].set_ylabel(labels[0], fontsize=8)
    axes[1, 0].set_ylabel(labels[1], fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def lines(section: str, sim: dict, real: dict, labels, out: Path, ylabel: str) -> None:
    """One panel per curve; the simulator in blue, MIMIC-IV in orange."""
    plt = _plt()
    names = list(real[section])
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.0))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names, strict=True):
        for src, cc, lab in (("sim", sim, labels[0]), ("mimic", real, labels[1])):
            cur = cc[section].get(name)
            if cur is None:
                continue
            cat = isinstance(cur["x"][0], str)
            x = np.arange(len(cur["x"])) if cat else np.asarray(cur["x"], float)
            ys = cur["y"] if "y" in cur else cur["p50"]
            y = np.array([np.nan if v is None else v for v in ys], float)
            ax.plot(
                x,
                y,
                color=COLORS[src],
                linewidth=2,
                marker="o",
                markersize=3,
                label=lab.split("\n")[0],
            )
            if "p25" in cur:
                lo = np.array([np.nan if v is None else v for v in cur["p25"]], float)
                hi = np.array([np.nan if v is None else v for v in cur["p75"]], float)
                ax.fill_between(x, lo, hi, color=COLORS[src], alpha=0.15, linewidth=0)
            if cat:
                ax.set_xticks(x, cur["x"], fontsize=7, rotation=30)
        ax.set_title(name, fontsize=8)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.5)
        _clean(ax)
    axes[0].set_ylabel(ylabel, fontsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# Histograms for the team site: key -> (title, lower, upper, bins)
SITE_PANELS = {
    "map_all_readings_48h": ("MAP readings (mmHg)", 30, 120, 30),
    "map_hours_below_65": ("Hours with MAP < 65", 0, 36, 24),
    "lactate_all_readings_48h": ("Lactate readings (mmol/L)", 0, 12, 24),
    "vaso_max_dose": ("Largest vasopressor dose (mcg/kg/min)", 0, 1.2, 24),
    "vaso_hours_on": ("Hours on vasopressor, of 48", 0, 48, 24),
    "bolus_litres_0_48h": ("Fluid given as boluses, 48 h (L)", 0, 8, 16),
    "map_gap_after_low": ("Hours to the next MAP after one below 65", 0, 2, 24),
    "vaso_hours_between_increases_per_stay": (
        "Hours between dose increases, per stay",
        0,
        6,
        24,
    ),
    "map_per_stay_48h": ("MAP readings per stay, 48 h", 20, 120, 25),
    "map_gap_after_normal": ("Hours to the next MAP after one of 65 or more", 0, 2, 24),
}


def site_hist(sim: dict, real: dict) -> dict:
    """Shares per bin on shared edges, for both sides; bins under MIN_N are None."""
    out = {}
    for key, (title, lo, hi, nb) in SITE_PANELS.items():
        edges = np.linspace(lo, hi, nb + 1)
        entry = {"title": title, "edges": [round(float(e), 4) for e in edges]}
        for side, d in (("sim", sim), ("mimic", real)):
            x = np.asarray(d.get(key, []), float)
            x = x[np.isfinite(x)]
            counts, _ = np.histogram(np.clip(x, lo, hi - 1e-9), edges)
            total = counts.sum()
            entry[side] = {
                "n": int(len(x)),
                "median": round(float(np.median(x)), 3) if len(x) >= MIN_N else None,
                "share": [
                    round(float(c / total), 4) if c >= MIN_N else None for c in counts
                ]
                if total
                else [],
            }
        out[key] = entry
    return out


def _json(obj):
    if isinstance(obj, dict):
        return {str(k): _json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json(v) for v in obj]
    if isinstance(obj, float | np.floating):
        return None if not np.isfinite(obj) else round(float(obj), 4)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def submit() -> None:
    """Run this command, without --slurm, as a CPU job; wait, then print what it printed."""
    argv = [a for a in sys.argv[1:] if a != "--slurm"]
    script = Path(__file__).resolve().relative_to(paths.REPO_ROOT)
    command = f"cd {shlex.quote(str(paths.REPO_ROOT))} && uv run python {script} {shlex.join(argv)}"
    log_dir = paths.REPO_ROOT / "tmp"
    log_dir.mkdir(exist_ok=True)
    out = subprocess.run(
        [
            "sbatch",
            "--parsable",
            "--wait",
            "--partition=long-cpu",
            "--cpus-per-task=4",
            "--mem=32G",
            "--time=1:00:00",
            "--job-name=practice-stats",
            f"--output={log_dir / 'slurm-%j.out'}",
            f"--wrap={command}",
        ],
        capture_output=True,
        text=True,
    )
    job = out.stdout.strip().split(";")[0]
    log = log_dir / f"slurm-{job}.out"
    print(log.read_text() if log.exists() else out.stderr)
    print(f"job {job}, exit {out.returncode}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", choices=["demo", "full", "sim"], required=True)
    p.add_argument(
        "--eps", type=float, default=0.2, help="simulator clinician's random actions"
    )
    p.add_argument(
        "--cohort",
        choices=["all", "vaso", "shock"],
        default="all",
        help="MIMIC-IV: all stays, those given a vasopressor in 48 h, or septic shock (no CVICU)",
    )
    p.add_argument(
        "--slurm",
        action="store_true",
        help="run as a CPU job (waits for it, then prints its log): not on the login node",
    )
    args = p.parse_args()
    if args.slurm:
        submit()
        return

    sim_dir = paths.OUTPUTS_ROOT / "sim" / "practice"
    tag = f"eps{args.eps}"
    if args.data == "sim":
        stats, dists, curves = compute(from_sim(args.eps))
        out = sim_dir
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / f"dists-{tag}.npz", **dists)
        (out / f"curves-{tag}.json").write_text(json.dumps(_json(curves)))
        (out / f"stats-{tag}.json").write_text(json.dumps(_json(stats), indent=1))
    else:
        data = from_mimic(args.data)
        stats, dists, curves = compute(
            {"all": lambda x: x, "vaso": vaso_only, "shock": shock_only}[args.cohort](
                data
            )
        )
        out = paths.outputs_dir(args.data, "practice", args.cohort)
        out.mkdir(parents=True, exist_ok=True)
        (out / "stats.json").write_text(json.dumps(_json(stats), indent=1))
        (out / "curves.json").write_text(json.dumps(_json(curves)))
        sim_d, sim_c = sim_dir / f"dists-{tag}.npz", sim_dir / f"curves-{tag}.json"
        if sim_d.exists() and sim_c.exists():
            sim_stats = json.loads((sim_dir / f"stats-{tag}.json").read_text())
            labels = (
                f"Simulator, clinician eps {args.eps}\n"
                f"mortality {sim_stats['cohort']['mortality_mean']:.2f}",
                f"MIMIC-IV ({args.data}, {args.cohort} stays)\nmortality {stats['cohort']['mortality_mean']:.2f}",
            )
            sd, sc, rc = (
                dict(np.load(sim_d)),
                json.loads(sim_c.read_text()),
                _json(curves),
            )
            (out / "hist.json").write_text(json.dumps(site_hist(sd, dists)))
            histograms(
                CLINICIAN_PANELS, sd, dists, labels, out / "clinician.png", overlap=True
            )
            histograms(
                PATIENT_PANELS, sd, dists, labels, out / "patient.png", overlap=False
            )
            lines(
                "policy",
                sc,
                rc,
                labels,
                out / "policy.png",
                "share of hours with this action",
            )
            lines(
                "trajectories",
                sc,
                rc,
                labels,
                out / "trajectories.png",
                "median (25-75%)",
            )
            lines("outcomes", sc, rc, labels, out / "outcomes.png", "mortality")
        else:
            print(f"no figures: run the sim mode first ({sim_d} missing)")

    for section, val in stats.items():
        if section in ("outcomes", "trajectories"):
            continue
        print(f"\n[{section}]")
        for k, x in val.items():
            if k != "curves":
                print(f"  {k:44s} {json.dumps(_json(x))}")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
