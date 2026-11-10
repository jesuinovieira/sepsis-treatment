"""Variant stage: one learning problem from the facts.

The facts (``facts.py``) are every reading and every interval record of each stay. A
variant (``configs/variants/<name>.yaml``) turns them into a trajectory per stay:

1. ``window``: which part of the stay to use, in hours since sepsis onset. The
   whole stay when the bounds are null. What to do with a comfort-care order inside it.
2. ``step``: the clock. ``fixed`` steps of ``hours`` each, aligned to whole multiples
   since onset so a 4 h clock ticks at the same times for every patient. Or ``event``
   steps: one at the window start, then one at every prompt, where a prompt is a
   reading of a listed feature, a reading of a listed feature outside its band, or a
   dose change (a segment of a dose signal starting or stopping); prompts closer than
   ``min_gap_hours`` merge into one step, and a step is inserted whenever
   ``max_gap_hours`` pass without one, standing in for rounds. A step is a span
   ``[t_k, t_k+1)``; its length is ``dt_hours`` in the tuple file.
3. ``state``: the readings summarised per step with one rule per group (``mean``,
   ``last``, ``min``, ``max``, ``sum``), carried forward from earlier steps for at most
   ``carry_forward_hours``, with a ``<feature>_measured`` flag per step, an optional
   ``<feature>_age_hours`` (``recency``: hours since the feature was last read) and an
   optional subset of features. ``aggregate`` says which part of a multi-hour step the
   state comes from: its ``first`` hour, the whole step (``mean``), or its ``last`` hour.
4. ``actions``: each dose is the sum of its source signals over the step. A ``rate``
   signal is aggregated by the component's rule (``max`` / ``mean`` / ``sum``); an
   ``amount`` signal is the volume given in the step, prorated by overlap, either as is
   (``sum``, mL) or divided by the step length (``rate``, mL/h), so on an event clock a
   steady drip reads the same whatever the step length.
5. Bins: level 0 is a zero dose, levels 1..n-1 quantile bins of the non-zero doses,
   fitted on training rows; ``action = vaso_bin * n_fluid + fluid_bin``.

Steps before the window (``lookback``) are built too, so the carry-forward can seed
the first rows; they are dropped afterwards. Rewards, the split and imputation follow
in ``tuples.py``. Everything here is cheap, so variants are built on demand.
"""

from __future__ import annotations

import json
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from sepsis import paths
from sepsis.data import facts
from sepsis.mdp import schema

# the composed pair every variant ends with
DOSE_COLUMNS = [schema.VASO_RAW, schema.FLUID_RAW]
BIN_EDGES_FILE = "action_bins.json"
# doses and edges are rounded to this before binning, so summation order cannot flip a bin
BIN_DECIMALS = 9
STATE_AGGREGATES = ("first", "mean", "last")
RATE_AGGREGATES = ("sum", "max", "mean")  # for rate signals (vasopressors)
AMOUNT_AGGREGATES = ("sum", "rate")  # for amount signals (fluids): mL, or mL per hour
DOSE_AGGREGATES = RATE_AGGREGATES  # kept for callers that still import it
COMFORT_CARE = ("exclude", "truncate", "keep")
STEP_KINDS = ("fixed", "event")
AGE_SUFFIX = "_age_hours"
STEP_COLUMNS = ["stay_id", "k", "t_start", "t_end", "in_window"]
_RULES = {
    "mean": "avg(value)",
    "min": "min(value)",
    "max": "max(value)",
    "sum": "sum(value)",
    "last": "avg(value) FILTER (WHERE t_hours = ct)",
}


# --- window ---------------------------------------------------------------------------


def stay_windows(cohort: pd.DataFrame, wcfg: dict[str, Any]) -> pd.DataFrame:
    """Per stay, the part of it a variant uses: ``t0`` and ``t1`` in hours since onset.
    Stays the comfort-care rule excludes are left out."""
    rule = wcfg.get("comfort_care", "exclude")
    if rule not in COMFORT_CARE:
        raise ValueError(
            f"window.comfort_care must be one of {COMFORT_CARE}, got {rule!r}"
        )

    def h(col: str) -> pd.Series:
        return (cohort[col] - cohort["onset_time"]).dt.total_seconds() / 3600.0

    icu_in, icu_out, cmo = h("icu_intime"), h("icu_outtime"), h("cmo_time")
    # first whole hour since onset at or after ICU admission
    icu_first = np.ceil(icu_in)
    t0 = (
        icu_first
        if wcfg.get("start_hours") is None
        else pd.Series(float(wcfg["start_hours"]), index=cohort.index)
    )
    if wcfg.get("start_at_icu", True):
        t0 = np.maximum(t0, icu_first)
    t1 = (
        icu_out
        if wcfg.get("end_hours") is None
        else np.minimum(icu_out, float(wcfg["end_hours"]))
    )
    win = pd.DataFrame({"stay_id": cohort["stay_id"], "t0": t0, "t1": t1, "cmo": cmo})
    inside = win["cmo"].notna() & (win["cmo"] < win["t1"])
    if rule == "exclude":
        win = win[~inside]
    elif rule == "truncate":
        win.loc[inside, "t1"] = win.loc[inside, "cmo"]
    win = win[win["t1"] > win["t0"]]
    return win[["stay_id", "t0", "t1"]].reset_index(drop=True)


# --- clock ----------------------------------------------------------------------------


def make_steps(
    windows: pd.DataFrame,
    scfg: dict[str, Any],
    lookback_hours: int,
    readings: pd.DataFrame | None = None,
    intervals: pd.DataFrame | None = None,
    groups: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """One row per step: ``stay_id``, ``k``, ``t_start``, ``t_end``, ``in_window``. Steps
    before ``t0`` (``k < 0``) are hourly and exist only to seed the carry-forward.

    ``fixed``: steps of ``hours``; with ``align_to_onset`` the grid ticks at whole
    multiples of ``hours`` since onset, so the first and last steps may be short.
    ``event``: a step at ``t0`` and at every prompt (see ``_event_times``); needs the
    readings, the intervals and the feature groups."""
    kind = scfg.get("kind", "fixed")
    if kind not in STEP_KINDS:
        raise ValueError(f"step.kind must be one of {STEP_KINDS}, got {kind!r}")
    if kind == "event":
        if readings is None or intervals is None or groups is None:
            raise ValueError(
                "event steps need the readings, the intervals and the feature groups"
            )
        starts = _event_times(windows, scfg, readings, intervals, groups)
    frames = []
    for row in windows.itertuples(index=False):
        if kind == "fixed":
            hours = float(scfg["hours"])
            grid0 = (
                np.floor(row.t0 / hours) * hours
                if scfg.get("align_to_onset", True)
                else row.t0
            )
            idx = np.arange(0, int(np.ceil((row.t1 - grid0) / hours)))
            s = grid0 + hours * idx
            e = s + hours
            s = np.maximum(s, row.t0)
            keep = e > row.t0
            s, e = s[keep], e[keep]
        else:
            s = starts.get(row.stay_id, np.array([row.t0]))
            e = np.append(s[1:], row.t1)
        # hourly lookback steps
        back = row.t0 - np.arange(lookback_hours, 0, -1, dtype=float)
        frames.append(
            pd.DataFrame(
                {
                    "stay_id": row.stay_id,
                    "t_start": np.concatenate([back, s]),
                    "t_end": np.concatenate([back + 1.0, e]),
                    "in_window": np.concatenate(
                        [np.zeros(len(back), bool), np.ones(len(s), bool)]
                    ),
                }
            )
        )
    df = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["stay_id", "t_start"], kind="stable")
        .reset_index(drop=True)
    )
    n_lookback = df.groupby("stay_id")["in_window"].transform(lambda x: int((~x).sum()))
    df["k"] = df.groupby("stay_id").cumcount() - n_lookback
    return df[STEP_COLUMNS]


def _event_times(
    windows: pd.DataFrame,
    scfg: dict[str, Any],
    readings: pd.DataFrame,
    intervals: pd.DataFrame,
    groups: dict[str, list[str]],
) -> dict[int, np.ndarray]:
    """Per stay, the sorted step start times of an event clock inside ``[t0, t1)``."""
    trig = scfg.get("triggers") or {}
    min_gap = float(scfg.get("min_gap_hours", 0.0))
    max_gap = scfg.get("max_gap_hours")
    names: set[str] = set()
    for item in trig.get("readings") or []:
        names |= set(groups[item]) if item in groups else {str(item)}
    bands: dict[str, list] = trig.get("bands") or {}
    unknown = (names | set(bands)) - {f for cols in groups.values() for f in cols}
    if unknown:
        raise ValueError(f"step.triggers names unknown features: {sorted(unknown)}")

    win = windows.set_index("stay_id")
    cand = [windows[["stay_id", "t0"]].rename(columns={"t0": "t"})]
    r = readings[readings["feature"].isin(names | set(bands))]
    if bands:
        out = pd.Series(False, index=r.index)
        for f, (lo, hi) in bands.items():
            v = r["feature"] == f
            out |= v & ((r["value"] < lo) if lo is not None else False) | v & (
                (r["value"] > hi) if hi is not None else False
            )
        r = r[r["feature"].isin(names) | out]
    cand.append(r[["stay_id", "t_hours"]].rename(columns={"t_hours": "t"}))
    if trig.get("dose_change", False):
        d = intervals[intervals["kind"].isin(["rate", "amount"])]
        cand.append(d[["stay_id", "start_hours"]].rename(columns={"start_hours": "t"}))
        cand.append(d[["stay_id", "end_hours"]].rename(columns={"end_hours": "t"}))
    c = pd.concat(cand, ignore_index=True)
    c = c[c["stay_id"].isin(win.index)]
    c = c[
        (c["t"] >= c["stay_id"].map(win["t0"])) & (c["t"] < c["stay_id"].map(win["t1"]))
    ]

    out: dict[int, np.ndarray] = {}
    for stay, g in c.groupby("stay_id"):
        times = np.unique(g["t"].to_numpy(dtype=float))
        kept = [times[0]]
        for t in times[1:]:
            if t - kept[-1] >= min_gap:
                kept.append(t)
        if max_gap is not None:
            filled = [kept[0]]
            for t in kept[1:] + [float(win.loc[stay, "t1"])]:
                while t - filled[-1] > float(max_gap):
                    nxt = filled[-1] + float(max_gap)
                    # do not create a step shorter than the minimum gap
                    if t - nxt < min_gap:
                        break
                    filled.append(nxt)
                if t < win.loc[stay, "t1"]:
                    filled.append(t)
            kept = filled
        out[int(stay)] = np.array(kept, dtype=float)
    return out


# --- state ----------------------------------------------------------------------------


def _state_spans(steps: pd.DataFrame, aggregate: str) -> pd.DataFrame:
    """The part of each step the state is read from."""
    if aggregate not in STATE_AGGREGATES:
        raise ValueError(
            f"state.aggregate must be one of {STATE_AGGREGATES}, got {aggregate!r}"
        )
    s = steps.copy()
    if aggregate == "first":
        s["w0"], s["w1"] = s["t_start"], np.minimum(s["t_end"], s["t_start"] + 1.0)
    elif aggregate == "last":
        s["w0"], s["w1"] = np.maximum(s["t_start"], s["t_end"] - 1.0), s["t_end"]
    else:
        s["w0"], s["w1"] = s["t_start"], s["t_end"]
    return s


def _summaries(
    con: duckdb.DuckDBPyConnection,
    names: list[str],
    rule: str,
    minima: list[str],
    right_closed: bool,
    span: tuple[str, str],
) -> pd.DataFrame:
    """Per step and feature, the rule over the readings in ``span``; wide, plus ``_min`` extras."""
    if rule not in _RULES:
        raise ValueError(f"summary rule must be one of {sorted(_RULES)}, got {rule!r}")
    lo, hi = span
    cond = (
        f"x.t_hours > s.{lo} AND x.t_hours <= s.{hi}"
        if right_closed
        else f"x.t_hours >= s.{lo} AND x.t_hours < s.{hi}"
    )
    con.register("wanted", pd.DataFrame({"feature": names}))
    long = con.execute(f"""
        WITH r AS (
            SELECT s.stay_id, s.k, x.feature, x.t_hours, x.value
            FROM steps s
            JOIN readings x ON x.stay_id = s.stay_id AND {cond}
            WHERE x.feature IN (SELECT feature FROM wanted)
        ), timed AS (
            SELECT *, max(t_hours) OVER (PARTITION BY stay_id, k, feature) AS ct FROM r
        )
        SELECT stay_id, k, feature, {_RULES[rule]} AS value, min(value) AS vmin
        FROM timed GROUP BY stay_id, k, feature
    """).df()
    cols = names + [c + facts.MIN_SUFFIX for c in minima]
    if long.empty:
        return pd.DataFrame(columns=["stay_id", "k"] + cols)
    wide = long.pivot(index=["stay_id", "k"], columns="feature", values="value")
    for c in minima:
        wide[c + facts.MIN_SUFFIX] = long[long["feature"] == c].set_index(
            ["stay_id", "k"]
        )["vmin"]
    for c in cols:
        if c not in wide.columns:
            wide[c] = np.nan
    return wide[cols].reset_index()


def _carry(df: pd.DataFrame, cols: list[str], cap: float | None) -> pd.DataFrame:
    """Carry each column forward within a stay while the step it was last measured in
    started at most ``cap`` hours before the current step (``None`` = no limit)."""
    stays = df["stay_id"]
    for c in cols:
        last_t = df["t_start"].where(df[c].notna()).groupby(stays).ffill()
        df[c] = df[c].groupby(stays).ffill()
        if cap is not None:
            df.loc[(df["t_start"] - last_t) > float(cap), c] = np.nan
    return df


def summarise_state(
    readings: pd.DataFrame,
    steps: pd.DataFrame,
    cfg: dict[str, Any],
    vcfg: dict[str, Any],
) -> pd.DataFrame:
    """Per in-window step: the chosen features summarised, carried forward and flagged."""
    scfg = vcfg["state"]
    flags = bool(scfg.get("measured_flags", True))
    recency = bool(scfg.get("recency", False))
    caps: dict[str, Any] = scfg["carry_forward_hours"]
    overrides: dict[str, str] = scfg.get("summary") or {}
    groups = facts.feature_groups(cfg)
    unknown = set(caps) - set(groups)
    if unknown:
        raise ValueError(f"carry_forward_hours names unknown groups: {sorted(unknown)}")
    spans = _state_spans(steps, scfg.get("aggregate", "first"))

    con = duckdb.connect()
    try:
        con.register("steps", spans)
        con.register("readings", readings[["stay_id", "t_hours", "feature", "value"]])
        values, measured = [], []
        for group, spec in cfg["observations"]["groups"].items():
            names = [n for n, _ in facts.columns(spec["columns"])]
            rule, minima = (
                overrides.get(group, spec["rule"]),
                list(spec.get("minima", [])),
            )
            values.append(_summaries(con, names, rule, minima, False, ("w0", "w1")))
            measured.append(
                _summaries(con, names, "max", [], False, ("t_start", "t_end"))
            )
        values.append(
            _summaries(
                con,
                facts.SOFA_COLUMNS,
                overrides.get("sofa", "max"),
                [],
                True,
                ("w0", "w1"),
            )
        )
        measured.append(
            _summaries(con, facts.SOFA_COLUMNS, "max", [], True, ("t_start", "t_end"))
        )
        values.append(
            _summaries(
                con,
                facts.URINE_FEATURES,
                overrides.get("urine_output", "sum"),
                [],
                False,
                ("w0", "w1"),
            )
        )
        measured.append(
            _summaries(
                con, facts.URINE_FEATURES, "sum", [], False, ("t_start", "t_end")
            )
        )
    finally:
        con.close()

    ages = (
        _last_reading_times(
            readings,
            spans,
            [
                c
                for g, cols in groups.items()
                if g in caps
                for c in cols
                if not c.endswith(facts.MIN_SUFFIX)
            ],
        )
        if recency
        else None
    )
    df = steps[STEP_COLUMNS].copy()
    for piece in values:
        df = df.merge(piece, on=["stay_id", "k"], how="left")
    ranges = cfg["observations"].get("plausible_ranges") or {}
    for c in facts.URINE_FEATURES:
        if c in ranges:
            df[c] = df[c].where(df[c].between(*ranges[c]))
    flag_frame = steps[["stay_id", "k"]].copy()
    for piece in measured:
        flag_frame = flag_frame.merge(piece, on=["stay_id", "k"], how="left")
    # a total outside its range counts as not measured
    for c in facts.URINE_FEATURES:
        if c in ranges:
            flag_frame[c] = flag_frame[c].where(flag_frame[c].between(*ranges[c]))

    df = df.sort_values(["stay_id", "t_start"]).reset_index(drop=True)
    flag_frame = flag_frame.set_index(["stay_id", "k"]).reindex(
        pd.MultiIndex.from_frame(df[["stay_id", "k"]])
    )
    ordered: list[str] = []
    new_flags: dict[str, np.ndarray] = {}
    for group, cols in groups.items():
        if group in ("intervals", "static"):
            continue
        cols = [c for c in cols if c in df.columns]
        if group in caps:
            df = _carry(df, cols, caps[group])
        ordered += cols
        if flags and group in caps:
            for c in [c for c in cols if not c.endswith(facts.MIN_SUFFIX)]:
                new_flags[c + facts.MEASURED_SUFFIX] = (
                    flag_frame[c].notna().to_numpy().astype(np.int8)
                )
                ordered.append(c + facts.MEASURED_SUFFIX)
        if recency and group in caps:
            for c in [c for c in cols if not c.endswith(facts.MIN_SUFFIX)]:
                new_flags[c + AGE_SUFFIX] = (
                    ages[c].to_numpy()
                    if c in ages.columns
                    else np.full(len(df), np.nan)
                )
                ordered.append(c + AGE_SUFFIX)
    df = pd.concat([df, pd.DataFrame(new_flags, index=df.index)], axis=1)
    df = df[df["in_window"]].reset_index(drop=True)
    return df[["stay_id", "k", "t_start", "t_end"] + ordered].copy()


def _last_reading_times(
    readings: pd.DataFrame, spans: pd.DataFrame, names: list[str]
) -> pd.DataFrame:
    """Per step and feature, hours since the latest reading known by the end of the state
    window (0 when read inside it; NaN when never read), indexed like ``spans``."""
    con = duckdb.connect()
    try:
        con.register("steps", spans[["stay_id", "k", "t_start", "w1"]])
        con.register("readings", readings[["stay_id", "t_hours", "feature"]])
        con.register("wanted", pd.DataFrame({"feature": names}))
        long = con.execute("""
            SELECT s.stay_id, s.k, x.feature, greatest(0.0, s.t_start - max(x.t_hours)) AS age
            FROM steps s JOIN readings x ON x.stay_id = s.stay_id AND x.t_hours < s.w1
            WHERE x.feature IN (SELECT feature FROM wanted)
            GROUP BY s.stay_id, s.k, s.t_start, x.feature
        """).df()
    finally:
        con.close()
    idx = pd.MultiIndex.from_frame(
        spans.sort_values(["stay_id", "t_start"])[["stay_id", "k"]]
    )
    if long.empty:
        return pd.DataFrame(index=idx)
    return long.pivot(index=["stay_id", "k"], columns="feature", values="age").reindex(
        idx
    )


def context_and_static(
    intervals: pd.DataFrame, cohort: pd.DataFrame, state: pd.DataFrame
) -> pd.DataFrame:
    """Ventilation flags and weight over each step, and the per-stay constants."""
    con = duckdb.connect()
    try:
        con.register("steps", state[["stay_id", "k", "t_start", "t_end"]])
        con.register(
            "intervals",
            intervals[["stay_id", "signal", "start_hours", "end_hours", "value"]],
        )
        exprs = ", ".join(
            f"max(CASE WHEN i.signal = '{s}' THEN i.value END) AS {s}"
            for s in facts.INTERVAL_FEATURES
        )
        ctx = con.execute(f"""
            SELECT s.stay_id, s.k, {exprs}
            FROM steps s JOIN intervals i
              ON i.stay_id = s.stay_id AND i.start_hours < s.t_end AND i.end_hours > s.t_start
            GROUP BY s.stay_id, s.k
        """).df()
    finally:
        con.close()
    df = state.merge(ctx, on=["stay_id", "k"], how="left")
    for s in facts.VENT_SIGNALS:
        df[s] = df[s].fillna(0).astype(np.int8)
    df["weight"] = df.groupby("stay_id", sort=False)["weight"].transform(
        lambda s: s.ffill().bfill()
    )
    static = cohort[["stay_id", "age", "gender", "height", "charlson"]].assign(
        female=lambda d: (d["gender"] == "F").astype(np.int8)
    )
    return df.merge(
        static[["stay_id"] + facts.STATIC_FEATURES], on="stay_id", how="left"
    )


def select_features(
    df: pd.DataFrame, features: list[str] | None, flags: bool
) -> pd.DataFrame:
    """Keep the listed features (and their flags when present) in file order. ``None`` keeps all."""
    keys = ["stay_id", "k", "t_start", "t_end"]
    if features is None:
        return df
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"state.features not in the facts: {missing}")
    keep = (
        set(features)
        | {f + facts.MEASURED_SUFFIX for f in features}
        | {f + AGE_SUFFIX for f in features}
    )
    return df[keys + [c for c in df.columns if c in keep]]


# --- actions --------------------------------------------------------------------------


def summarise_actions(
    intervals: pd.DataFrame, steps: pd.DataFrame, acfg: dict[str, Any]
) -> pd.DataFrame:
    """Per step: the two composed doses. Each source signal is aggregated over the step
    by its kind, then sources are summed. Rate signals (``vaso``) follow the component's
    rule. Amount signals (``fluid``) are prorated to the step: ``sum`` keeps the mL,
    ``rate`` divides by the step length so a steady drip is step-length invariant."""
    rules = {k: acfg[k]["aggregate"] for k in ("vaso", "fluid")}
    if rules["vaso"] not in RATE_AGGREGATES:
        raise ValueError(
            f"actions.vaso.aggregate must be one of {RATE_AGGREGATES}, got {rules['vaso']!r}"
        )
    if rules["fluid"] not in AMOUNT_AGGREGATES:
        raise ValueError(
            f"actions.fluid.aggregate must be one of {AMOUNT_AGGREGATES}, got {rules['fluid']!r}"
        )
    wanted = {s for k in ("vaso", "fluid") for s in acfg[k]["source"]}
    missing = wanted - set(intervals["signal"])
    if missing:
        raise ValueError(f"actions source signals not in the facts: {sorted(missing)}")
    con = duckdb.connect()
    try:
        con.register("steps", steps[["stay_id", "k", "t_start", "t_end"]])
        con.register(
            "intervals",
            intervals[
                ["stay_id", "signal", "kind", "start_hours", "end_hours", "value"]
            ],
        )
        con.register("wanted", pd.DataFrame({"signal": sorted(wanted)}))
        rate_rule = {
            "max": "max(i.value)",
            "mean": "avg(i.value)",
            "sum": "sum(i.value)",
        }
        # mL in the step, or mL per hour of step (a step is never shorter than a second)
        per_hour = (
            "/ greatest(s.t_end - s.t_start, 1.0 / 3600)"
            if rules["fluid"] == "rate"
            else ""
        )
        long = con.execute(f"""
            SELECT s.stay_id, s.k, i.signal,
                   CASE WHEN i.kind = 'amount'
                        THEN sum(i.value * (least(i.end_hours, s.t_end) - greatest(i.start_hours, s.t_start))
                                 / greatest(i.end_hours - i.start_hours, 1.0 / 3600)) {per_hour}
                        ELSE {rate_rule[rules["vaso"]]} END AS value
            FROM steps s
            JOIN intervals i ON i.stay_id = s.stay_id AND i.start_hours < s.t_end AND i.end_hours > s.t_start
            WHERE i.signal IN (SELECT signal FROM wanted)
            GROUP BY s.stay_id, s.k, s.t_start, s.t_end, i.signal, i.kind
        """).df()
    finally:
        con.close()
    wide = (
        long.pivot(index=["stay_id", "k"], columns="signal", values="value")
        if not long.empty
        else pd.DataFrame()
    )
    out = (
        steps[["stay_id", "k", "t_start", "t_end"]].merge(
            wide.reset_index(), on=["stay_id", "k"], how="left"
        )
        if not long.empty
        else steps[["stay_id", "k", "t_start", "t_end"]].copy()
    )
    for name, col in (("vaso", schema.VASO_RAW), ("fluid", schema.FLUID_RAW)):
        srcs = [s for s in acfg[name]["source"] if s in out.columns]
        out[col] = out[srcs].sum(axis=1).fillna(0.0).astype(float) if srcs else 0.0
    return out[["stay_id", "k", "t_start", "t_end"] + DOSE_COLUMNS]


# --- bins -----------------------------------------------------------------------------


def fit_bins(df: pd.DataFrame, vcfg: dict[str, Any]) -> dict[str, Any]:
    """Quantile edges of the non-zero composed doses. ``df`` should be the training rows."""
    n_vaso = int(vcfg["actions"]["vaso"]["bins"])
    n_fluid = int(vcfg["actions"]["fluid"]["bins"])
    assert (n_vaso, n_fluid) == (schema.N_VASO_BINS, schema.N_FLUID_BINS), (
        "bins must match schema.py"
    )
    edges = {}
    for col, n in ((schema.VASO_RAW, n_vaso), (schema.FLUID_RAW, n_fluid)):
        nonzero = df.loc[df[col] > 0, col].to_numpy()
        qs = np.arange(1, n - 1) / (n - 1)
        edges[col] = (
            np.round(np.quantile(nonzero, qs), BIN_DECIMALS).tolist()
            if len(nonzero)
            else []
        )
    return {
        "edges": edges,
        "n_rows": int(len(df)),
        "n_bins": {"vaso": n_vaso, "fluid": n_fluid},
    }


def _bin(values: pd.Series, edges: list[float]) -> np.ndarray:
    x = np.round(values.to_numpy(dtype=float), BIN_DECIMALS)
    # 1 for (0, e1], ..., n-1 for > e_last
    out = 1 + np.digitize(x, np.round(edges, BIN_DECIMALS), right=True)
    return np.where(x > 0, out, 0).astype(np.int8)


def apply_bins(df: pd.DataFrame, bins: dict[str, Any]) -> pd.DataFrame:
    df = df.copy()
    df[schema.VASO_BIN] = _bin(df[schema.VASO_RAW], bins["edges"][schema.VASO_RAW])
    df[schema.FLUID_BIN] = _bin(df[schema.FLUID_RAW], bins["edges"][schema.FLUID_RAW])
    df[schema.ACTION] = (
        df[schema.VASO_BIN].astype(np.int16) * bins["n_bins"]["fluid"]
        + df[schema.FLUID_BIN]
    ).astype(np.int8)
    return df


def read_bins(mode: paths.Mode, variant_name: str = "default") -> dict[str, Any]:
    return json.loads(
        (paths.variant_dir(mode, variant_name) / BIN_EDGES_FILE).read_text()
    )
