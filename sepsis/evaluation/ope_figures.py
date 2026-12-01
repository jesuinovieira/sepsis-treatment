"""Q2 figures: off-policy estimates against the true mortality, one question per figure.

    from sepsis.evaluation import ope_figures
    df = ope_figures.load("*-ope-full-*")    # results + each run's rescore.jsonl
    ope_figures.make_all(df, cfg, out)       # cfg: configs/sim/ope_figures.yaml

Every scatter puts the truth on x and the estimate on y: on the diagonal the estimate
is right, below it the estimator is optimistic. Small dots are seeds, in the policy's
colour and shape; the large marker is its median seed, with bars over the middle half
of the seeds (`summary`). Each panel prints the RMSE, the policies' median effective
sample size for a weighted estimate, and how many points have a value when some do
not. Mean error, rank correlation and the logged baseline are in the tables
(`per_policy.csv`, `accuracy.csv`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Categorical slots 1-3 of the reference palette: the first three validate on all pairs,
# as a scatter needs. Shape repeats the class so colour is never the only cue.
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]
MARKERS = ["o", "s", "^"]
# The clinician copy is a reference, so it wears the neutral grey of the clinician's
# line and its own shape, not a fourth hue (a scatter validates three).
COPY_COLOUR, COPY_MARKER = "#8a8882", "D"
INK, MUTED = "#0b0b0b", "#52514e"
SHADE = "#efeeec"  # wrong-direction quadrants of a change figure
TICK_STEP = 0.2  # mortality ticks on every scatter, with the shared `scatter_range`


def run_folders(runs: str | list[str]) -> list[Path]:
    """The run folders of one or several patterns: each a run folder, or a pattern
    under outputs/sim/runs/. A pattern that matches nothing adds nothing."""
    from sepsis.evaluation.harness import RUNS_DIR

    out: list[Path] = []
    for pattern in [runs] if isinstance(runs, str) else runs:
        found = sorted(Path(pattern).glob("results.jsonl"))
        if not found and not Path(pattern).is_absolute():
            found = sorted(RUNS_DIR.glob(f"{pattern}/results.jsonl"))
        out += [f.parent for f in found]
    return out


def load(runs: str | list[str]) -> pd.DataFrame:
    """`results.load` of the run folders of `runs` (`run_folders`), with each run's
    `rescore.jsonl` (05_ope_rescore.py) joined on seed and policy, estimator settings
    computed after the run, and the clinician randomness it ran at (`clinician_eps`).

    The randomness is read from the config saved in the run folder, never from the
    folder's name: a run named for one level and run at another lands with the level
    it really had.
    """
    import json

    import yaml

    from sepsis.evaluation import results

    folders = run_folders(runs)
    if not folders:
        raise FileNotFoundError(f"no run folder matches {runs}")
    df = results.load(folders)
    by_run = {json.loads((f / "manifest.json").read_text())["run"]: f for f in folders}
    eps = {
        run: yaml.safe_load((f / "config.yaml").read_text())["data"]["clinician_eps"]
        for run, f in by_run.items()
    }
    df["clinician_eps"] = df["run"].map(eps)
    return add_rescore(df, folders)


def add_rescore(df: pd.DataFrame, folders: list[Path]) -> pd.DataFrame:
    """`df` (`results.load` of `folders`) with each run's `rescore.jsonl`
    (05_ope_rescore.py) joined on run, seed and policy; unchanged if none has one."""
    import json

    by_run = {json.loads((f / "manifest.json").read_text())["run"]: f for f in folders}
    extra = [
        json.loads(line) | {"run": run}
        for run in df["run"].unique()
        if (by_run[run] / "rescore.jsonl").exists()
        for line in (by_run[run] / "rescore.jsonl").read_text().splitlines()
        if line
    ]
    if not extra:
        return df
    return df.merge(pd.DataFrame(extra), on=["run", "seed", "policy"], how="left")


def add_derived(df: pd.DataFrame, derived: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Columns made from others, in order (a later one may use an earlier one):
    `name: {by: col, v1: a, v2: b}`: each row takes column `a` where `col == v1`, `b`
    where `col == v2` (missing elsewhere), e.g. the previous-state estimate of every
    policy whatever its own timing; `name: {minus: [a, b]}`: column `a` minus `b`, e.g.
    the change from the clinician's logged mortality."""
    df = df.copy()
    for name, spec in derived.items():
        spec = dict(spec)
        if "minus" in spec:
            a, b = spec["minus"]
            df[name] = df[a] - df[b] if a in df and b in df else np.nan
            continue
        by = spec.pop("by")
        df[name] = np.nan
        for value, col in spec.items():
            if col in df:
                rows = df[by] == value
                df.loc[rows, name] = df.loc[rows, col]
    return df


def learners(df: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Rows of learned policies (the clinician has no estimates of its own)."""
    return df[df["kind"].isin(classes)]


def _is_copy(row: pd.Series) -> bool:
    """The sampled clone: it draws from the clinician's estimated probabilities."""
    return row["kind"] == "bc" and row.get("sample") is True


def short_label(
    row: pd.Series,
    kind: bool = True,
    hours: bool = True,
    support: bool = False,
    timing: bool = True,
) -> str:
    """'FQI 2 h', 'FQI 4 h overlapping', 'FQI 4 h no support', 'clinician copy 4 h'.

    The states a policy was trained on: `overlapping` (the window of the decision,
    which already holds the patient's response, align=same) or `previous` (the window
    before, what the doctor sees when deciding, align=before).
    A figure leaves out what all its policies share (`kind`, `hours`, `timing`);
    with `support` the support constraint is named either way, for a figure that
    compares it. The sampled clone is the clinician copy: it draws from the
    clinician's estimated probabilities.
    """
    copy = _is_copy(row)
    parts = []
    if kind or copy:
        parts.append("clinician copy" if copy else str(row["kind"]).upper())
    if hours:
        parts.append(f"{row['hours']:g} h")
    if timing:
        parts.append("overlapping" if row.get("align") == "same" else "previous")
    if row["kind"] == "fqi":
        has = not pd.isna(row.get("support"))
        if support:
            parts.append("with support constraint" if has else "no support constraint")
        elif not has:
            parts.append("no support")
    return " ".join(parts) or str(row["kind"]).upper()


def figure_labels(d: pd.DataFrame) -> tuple[dict[str, str], str]:
    """Each policy's label in a figure, and a note on what they all share."""
    one_kind = d["kind"].nunique() == 1
    one_hours = d["hours"].nunique() == 1
    fqi = d[d["kind"] == "fqi"]
    support = fqi["support"].isna().nunique() > 1
    timing = d["align"].nunique() > 1
    labels = {
        n: short_label(g.iloc[0], not one_kind, not one_hours, support, timing)
        for n, g in d.groupby("policy")
    }
    note = f"all {d['hours'].iloc[0]:g} h windows" if one_hours else ""
    return labels, note


def _matches(d: pd.DataFrame, spec: dict[str, Any]) -> pd.Series:
    """Rows whose columns equal every value of `spec`. None matches a missing value
    and `any` a value that is there, whatever it is (a support constraint tuned per
    window)."""
    mask = pd.Series(True, index=d.index)
    for col, val in spec.items():
        if val is None:
            mask &= d[col].isna()
        elif val == "any":
            mask &= d[col].notna()
        else:
            mask &= d[col] == val
    return mask


def best_per_class(
    df: pd.DataFrame,
    classes: list[str],
    criterion: str = "mortality",
    prefer: dict[str, Any] | None = None,
) -> list[str]:
    """Per class, the policy with the lowest mean `criterion` over the seeds.

    With `prefer`, a policy matching it wins whenever its mean is within one standard
    deviation (across seeds) of the class's lowest: a tie in the data is broken by a
    setting chosen in advance, so the same policy appears in every figure.
    """
    d = learners(df, classes)
    out = []
    for k in classes:
        g = d[d["kind"] == k]
        if g.empty:
            continue
        stats = g.groupby("policy")[criterion].agg(["mean", "std"])
        best = stats["mean"].idxmin()
        if prefer:
            ok = set(g.loc[_matches(g, prefer), "policy"])
            within = stats["mean"] <= stats.loc[best, "mean"] + stats.loc[best, "std"]
            tied = stats[within & stats.index.isin(ok)]
            if not tied.empty:
                best = tied["mean"].idxmin()
        out.append(best)
    return out


def select(df: pd.DataFrame, spec: Any, cfg: dict[str, Any]) -> pd.DataFrame:
    """Rows of the policies a figure asks for: `all`, `best`, a column filter, or a
    list of filters (their union)."""
    d = learners(df, cfg["classes"])
    if spec == "all":
        return d
    if spec == "best":
        b = cfg["best"]
        keep = best_per_class(df, cfg["classes"], b["criterion"], b.get("prefer"))
        if cfg.get("control") in set(d["policy"]):
            keep.append(cfg["control"])
        return d[d["policy"].isin(keep)]
    specs = spec if isinstance(spec, list) else [spec]
    mask = pd.Series(False, index=d.index)
    for s in specs:
        mask |= _matches(d, s)
    return d[mask]


def accuracy(d: pd.DataFrame, est: str, truth: str = "mortality") -> dict[str, float]:
    """Points with a value, mean error and RMSE over them, the rank correlation of
    the policies' means (NaN under five policies, too few to rank), and for a
    weighted estimate the range of the policies' median ESS (`ess_lo`, `ess_hi`)."""
    ok = d.dropna(subset=[est])
    ess = (
        ok.groupby("policy")[f"{est}_ess"].median()
        if f"{est}_ess" in ok
        else pd.Series(dtype=float)
    )
    err = ok[est] - ok[truth]
    means = ok.groupby("policy")[[truth, est]].mean()
    rank = means[truth].rank().corr(means[est].rank()) if len(means) >= 5 else np.nan
    return {
        "n": len(ok),
        "of": len(d),
        "bias": float(err.mean()) if len(ok) else np.nan,
        "rmse": float(np.sqrt((err**2).mean())) if len(ok) else np.nan,
        "rank": float(rank),
        "ess_lo": float(ess.min()) if len(ess) else np.nan,
        "ess_hi": float(ess.max()) if len(ess) else np.nan,
    }


def picks(
    df: pd.DataFrame,
    estimators: list[str],
    classes: list[str],
    truth: str = "mortality",
) -> pd.DataFrame:
    """Per seed and estimator, the policy with the lowest estimate and its true value;
    the truth's own pick (the best policy on that seed) as estimator 'truth'."""
    d = learners(df, classes)
    out = []
    for est in [truth, *estimators]:
        if est not in d:
            continue
        for seed, g in d.dropna(subset=[est]).groupby("seed"):
            r = g.loc[g[est].idxmin()]
            out.append(
                {"estimator": est, "seed": seed, "policy": r["policy"], truth: r[truth]}
            )
    return pd.DataFrame(out)


def _style(
    d: pd.DataFrame, classes: list[str], colour_by: str = "kind"
) -> dict[str, tuple[str, str, bool]]:
    """Policy -> (colour, marker, hollow). Colour follows `colour_by` (the learner by
    default; the window or the support constraint in figures of one learner), shape
    the learner, hollow: trained on overlapping states. The clinician copy is grey."""

    def key(v: Any) -> str:
        return "none" if pd.isna(v) else str(v)

    learned = d[~d.apply(_is_copy, axis=1)]
    if colour_by == "kind":
        order = [k for k in classes if k in set(learned["kind"])]
    else:
        order = sorted({key(v) for v in learned[colour_by]})
    out = {}
    for name, g in d.groupby("policy"):
        row = g.iloc[0]
        if _is_copy(row):  # a reference, not a learner: the clinician's grey
            out[name] = (COPY_COLOUR, COPY_MARKER, False)
            continue
        value = row["kind"] if colour_by == "kind" else key(row[colour_by])
        colour = COLOURS[order.index(value) % len(COLOURS)]
        out[name] = (
            colour,
            MARKERS[classes.index(row["kind"])],
            row["align"] == "same",
        )
    return out


def _centre(g: pd.DataFrame, col: str, summary: str) -> tuple[float, float, float]:
    """A policy's summary of `col` over seeds: (centre, low, high). `mean_sd`: mean
    ± 1 SD; `median_iqr` (and `none`, for placing the label): median and the middle
    half of the seeds."""
    v = g[col].dropna()
    if summary == "mean_sd":
        return v.mean(), v.mean() - v.std(), v.mean() + v.std()
    return v.median(), v.quantile(0.25), v.quantile(0.75)


def _seed_dots(ax, x, y, colour, marker, hollow) -> None:
    """One dot per seed, in the policy's colour and shape (hollow: trained on overlapping states)."""
    ax.scatter(
        x, y, s=16, marker=marker, alpha=0.55, linewidths=0.8, zorder=1,
        facecolors="none" if hollow else colour, edgecolors=colour,
    )  # fmt: skip


def _summary_mark(ax, tx, ty, colour, marker, hollow, summary) -> None:
    """The policy's summary marker with its spread (skipped for `none`)."""
    if summary == "none":
        return
    (cx, xlo, xhi), (cy, ylo, yhi) = tx, ty
    ax.errorbar(
        cx, cy, xerr=[[cx - xlo], [xhi - cx]], yerr=[[cy - ylo], [yhi - cy]],
        fmt="none", ecolor=colour, lw=1.4, zorder=3,
    )  # fmt: skip
    ax.scatter(  # filled: a dark ring sets it apart from its dots; hollow: its colour
        cx, cy, s=70, marker=marker, zorder=4, linewidths=2.0 if hollow else 1.2,
        edgecolors=colour if hollow else INK, facecolors="white" if hollow else colour,
    )  # fmt: skip


def _scatter_panel(
    ax, d, est, cfg, labels, style, summary="median_iqr"
) -> dict[str, float]:
    truth = cfg["truth"]
    ok = d.dropna(subset=[est])
    rows = {}
    for name, g in ok.groupby("policy"):
        colour, marker, hollow = style[name]
        _seed_dots(ax, g[truth], g[est], colour, marker, hollow)
        tx, ty = _centre(g, truth, summary), _centre(g, est, summary)
        _summary_mark(ax, tx, ty, colour, marker, hollow, summary)
        rows[name] = {"tx": tx[0], "ty": ty[0]}
    _label_means(ax, pd.DataFrame.from_dict(rows, orient="index"), labels)
    return accuracy(d, est, truth)


def _compare_panel(ax, d, own, other, cfg, labels, style, summary="median_iqr") -> None:
    """Each policy scored two ways at the same truth: hollow on its own table (`own`),
    filled on the other (`other`), in the policy's colour."""
    truth = cfg["truth"]
    for name, g in d.groupby("policy"):
        colour, marker, _ = style[name]
        tx = _centre(g, truth, summary)
        ys = {}
        for col, hollow in ((own, True), (other, False)):
            _seed_dots(ax, g[truth], g[col], colour, marker, hollow)
            ys[col] = _centre(g, col, summary)
            _summary_mark(ax, tx, ys[col], colour, marker, hollow, summary)
        ax.text(
            tx[0] + 0.03, max(ys[own][0], ys[other][0]), labels[name], fontsize=7,
            color=INK, va="bottom",
        )  # fmt: skip


def _label_means(ax, means: pd.DataFrame, labels: dict[str, str]) -> None:
    """A label right of each mean marker, nudged up past the labels and other markers
    it would overlap, with a thin leader line when nudged."""
    lo, hi = ax.get_ylim()
    span = hi - lo
    gap, reach, dx = 0.045 * span, 0.24 * span, 0.04 * span
    placed: list[tuple[float, float]] = []  # labels already drawn, (x, y) of each
    for name, m in means.sort_values("ty").iterrows():
        x, y = m["tx"] + dx, m["ty"]
        # A label runs from x to about x + reach. Each obstacle: the range of x for
        # which this label would cover it, and its height.
        blocks = [(px - reach, px + reach, py) for px, py in placed] + [
            (o["tx"] - reach, o["tx"] + dx, o["ty"])
            for n, o in means.iterrows()
            if n != name
        ]
        while any(a <= x <= b and abs(y - by) < gap for a, b, by in blocks):
            y += gap / 3
        placed.append((x, y))
        if y - m["ty"] > gap / 2:
            ax.plot([m["tx"], x], [m["ty"], y], color=MUTED, lw=0.5, zorder=2)
        ax.text(x, y, labels[name], fontsize=7, color=INK, va="center", zorder=5)


def _ess_range(a: dict[str, float]) -> str:
    """The policies' median effective sample size, as one number or a range."""
    lo, hi = a["ess_lo"], a["ess_hi"]
    return f"{lo:.1f}" if round(lo, 1) == round(hi, 1) else f"{lo:.1f}–{hi:.1f}"


def _stats_line(a: dict[str, float]) -> str:
    """RMSE, and how many points have a value when some do not. The mean error and
    the rank correlation are in the tables (`per_policy.csv`, `accuracy.csv`)."""
    if not a["n"]:
        return f"no value (0/{a['of']})"
    text = f"RMSE {a['rmse']:.2f}"
    if not np.isnan(a["ess_lo"]):
        text += f" · ESS {_ess_range(a)}"
    if a["n"] < a["of"]:
        text += f" · {a['n']}/{a['of']} with a value"
    if "direction" in a:
        text += f" · right direction {a['direction']:.0%}"
    return text


def per_policy(d: pd.DataFrame, est: str, truth: str = "mortality") -> pd.DataFrame:
    """Per policy: seeds with a value, mean truth and estimate, mean error (estimate -
    truth), its SD across seeds, and RMSE."""
    ok = d.dropna(subset=[est]).assign(err=lambda x: x[est] - x[truth])
    g = ok.groupby("policy")
    return pd.DataFrame(
        {
            "seeds": g.size().reindex(d["policy"].unique(), fill_value=0),
            "truth": g[truth].mean(),
            "estimate": g[est].mean(),
            "error": g["err"].mean(),
            "error_sd": g["err"].std(),
            "rmse": g["err"].apply(lambda e: float(np.sqrt((e**2).mean()))),
        }
    )


def _frame(ax, lim, logged=None, change=False) -> None:
    """Shared axes and ticks, the diagonal (estimate = truth) and the logged line.
    `change`: both axes are changes from the clinician, so the clinician is 0 on each;
    the quadrants where the estimate gets the direction wrong are shaded."""
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--", zorder=0)
    if change:
        from matplotlib.patches import Rectangle

        lo, hi = lim  # truly worse but estimated better, and the reverse
        for xy, w, h in (((0, lo), hi, -lo), ((lo, 0), -lo, hi)):
            ax.add_patch(Rectangle(xy, w, h, color=SHADE, lw=0, zorder=0))
        ax.axhline(0, color=MUTED, lw=0.8, zorder=0)
        ax.axvline(0, color=MUTED, lw=0.8, zorder=0)
        ax.text(lim[1], lim[0], "wrong direction ", fontsize=7, color=MUTED,
                ha="right", va="bottom")  # fmt: skip
    elif logged is not None:
        ax.axhline(logged, color=MUTED, lw=1, ls=":", zorder=0)
        ax.text(
            lim[0], logged, f" clinician {logged:.2f}", fontsize=7,
            color=MUTED, va="bottom",
        )  # fmt: skip
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    first = np.ceil(lim[0] / TICK_STEP - 1e-9) * TICK_STEP
    ticks = np.round(np.arange(first, lim[1] + 1e-9, TICK_STEP), 6)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, colors=MUTED)


def _title(fig, text: str, subtitle: str = "") -> None:
    """The figure's question, and under it what its policies share, just above the
    panel titles. A suptitle in the layout would sit at the top of the canvas, far
    from square panels."""
    fig.canvas.draw()
    top = max(
        ax.title.get_window_extent().y1
        for ax in fig.axes
        if ax.get_visible() and ax.axison
    )
    y = top / fig.bbox.height + 0.015
    if subtitle:
        sub = fig.text(
            0.5, y, subtitle, ha="center", va="bottom", fontsize=8.5, color=MUTED
        )
        y += sub.get_window_extent().height / fig.bbox.height + 0.006
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=10, color=INK)


def _footnote(fig, note: dict[str, str] | None) -> None:
    """What the figure tests, what it shows and what is left to verify, under
    everything else, wrapped to the figure's width."""
    import textwrap

    if not note:
        return
    width = int(fig.get_figwidth() * 15)  # characters per line at this font size
    lines = []
    for key, name in (("tests", "Tests"), ("shows", "Shows"), ("verify", "To verify")):
        if note.get(key):
            lines += textwrap.wrap(f"{name}: {note[key]}", width)
    # A strip at the bottom, kept out of the layout by growing the figure and limiting
    # the layout to the rest. A figure legend placed by the layout ("outside lower")
    # would still sit at the very bottom, so it is anchored by hand just above the
    # strip, and its height is added to the strip.
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    legend_h = sum(lg.get_window_extent(r).height for lg in fig.legends) / fig.dpi
    strip = (len(lines) * 7.5 * 1.4 + 14) / 72  # inches
    h = fig.get_figheight()
    total = h + strip + legend_h
    fig.set_figheight(total)
    frac = strip / total
    for lg in fig.legends:
        lg.set_bbox_to_anchor((0.5, frac), transform=fig.transFigure)
        lg.set_loc("lower center")
    low = frac + legend_h / total
    fig.get_layout_engine().set(rect=(0, low, 1, 1 - low))  # left, bottom, w, h
    fig.text(
        0.0, frac - 4 / 72 / (h + strip), "\n".join(lines), ha="left", va="top",
        fontsize=7.5, color=MUTED, linespacing=1.4,
    )  # fmt: skip


def _legend(fig, style, d) -> None:
    """Classes and the hollow marker, for the figure without direct labels."""
    from matplotlib.lines import Line2D

    seen, handles = set(), []
    for name, (colour, marker, _) in style.items():
        kind = str(d.loc[d["policy"] == name, "kind"].iloc[0]).upper()
        if colour == COPY_COLOUR:
            kind = "clinician copy"
        if kind not in seen:
            seen.add(kind)
            handles.append(
                Line2D([], [], ls="", marker=marker, color=colour, ms=7, label=kind)
            )
    if any(h for _, _, h in style.values()):
        handles.append(
            Line2D([], [], ls="", marker="o", mfc="white", mec=MUTED, ms=7,
                   label="hollow: trained on overlapping states")
        )  # fmt: skip
    fig.legend(
        handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
        fontsize=8,
    )  # fmt: skip


def scatter_figure(
    df, fig_cfg, cfg, path: Path
) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    """One panel per estimator column, shared axes; returns each panel's accuracy
    and its per-policy table. A figure may override top-level keys (`truth`,
    `scatter_range`, ...) under `overrides`; with `change: true` both axes are changes
    from the clinician's logged mortality and each panel reports how often the
    estimate gets the direction right."""
    import matplotlib.pyplot as plt

    cfg = {**cfg, **fig_cfg.get("overrides", {})}
    change = fig_cfg.get("change", False)
    d = select(df, fig_cfg["policies"], cfg)
    if "compare" in fig_cfg:  # each panel: two columns of the same estimator
        panels = [p for p in fig_cfg["compare"] if p[0] in d and p[1] in d]
    else:
        panels = [c for c in fig_cfg["panels"] if c in d]
    labels, note = figure_labels(d)
    rename = fig_cfg.get("rename", {})  # label -> shorter label, per figure
    labels = {k: rename.get(v, v) for k, v in labels.items()}
    style = _style(d, cfg["classes"], fig_cfg.get("colour_by", "kind"))
    summary = cfg.get("summary", "median_iqr")
    cols = [c for p in panels for c in (p[:2] if isinstance(p, list) else [p])]
    vals = pd.concat([d[cfg["truth"]], *(d[c] for c in cols)]).dropna()
    lim = tuple(cfg.get("scatter_range", (0.0, 1.0)))  # shared, so figures compare
    if vals.min() < lim[0] or vals.max() > lim[1]:
        print(f"warning: {fig_cfg['name']} has values outside scatter_range")
    logged = df[cfg["logged"]].mean() if cfg["logged"] in df else None
    ncol = len(panels) if len(panels) <= 4 else 3
    nrow = -(-len(panels) // ncol)
    fig, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(4.0 * ncol, 3.7 * nrow + 0.3),
        squeeze=False,
        layout="constrained",
    )
    rows, tables = [], []
    fig.get_layout_engine().set(h_pad=0.2)
    for ax, panel in zip(axes.flat, panels, strict=False):
        _frame(ax, lim, logged, change)
        if isinstance(panel, list):
            own, other, name = panel
            _compare_panel(ax, d, own, other, cfg, labels, style, summary)
            a, b = accuracy(d, own, cfg["truth"]), accuracy(d, other, cfg["truth"])
            sub = f"overlapping: RMSE {a['rmse']:.2f}"
            if not np.isnan(a["ess_lo"]):
                sub += f", ESS {_ess_range(a)}"
            sub += f" · previous: RMSE {b['rmse']:.2f}"
            if not np.isnan(b["ess_lo"]):
                sub += f", ESS {_ess_range(b)}"
            ax.set_title(f"{name}\n{sub}", fontsize=8.5, color=INK)
            ests = [(own, a), (other, b)]
        else:
            a = _scatter_panel(ax, d, panel, cfg, labels, style, summary)
            if change:  # same sign as the true change (a zero counts as wrong)
                ok = d.dropna(subset=[panel, cfg["truth"]])
                a["direction"] = float(
                    (np.sign(ok[panel]) == np.sign(ok[cfg["truth"]])).mean()
                )
            ax.set_title(
                f"{cfg['estimators'].get(panel, panel)}\n{_stats_line(a)}",
                fontsize=8.5, color=INK,
            )  # fmt: skip
            ests = [(panel, a)]
        xlabel, ylabel = (
            ("true change from the clinician", "estimated change")
            if change
            else (f"true {cfg['truth']}", "estimate")
        )
        ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
        for est, acc in ests:
            rows.append({"figure": fig_cfg["name"], "estimator": est, **acc})
            pp = per_policy(d, est, cfg["truth"]).rename(index=labels)
            tables.append(pp.assign(figure=fig_cfg["name"], estimator=est))
    # the baseline: report the clinician's mortality, ignoring the policy
    base = cfg["logged"]
    if base in d and "compare" not in fig_cfg and not change:
        a = accuracy(d, base, cfg["truth"])
        rows.append({"figure": fig_cfg["name"], "estimator": f"{base} (baseline)", **a})
        pp = per_policy(d, base, cfg["truth"]).rename(index=labels)
        tables.append(pp.assign(figure=fig_cfg["name"], estimator=f"{base} (baseline)"))
    for ax in list(axes.flat)[len(panels) :]:
        ax.axis("off")
    _footnote(fig, fig_cfg.get("note"))
    _title(fig, fig_cfg["question"], fig_cfg.get("subtitle", note))
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return rows, tables


def selection_figure(df, sel_cfg, cfg, path: Path) -> pd.DataFrame:
    """True mortality of each estimator's pick, one dot per seed and one panel per
    candidate pool, the truth's own pick (the best policy on that seed) on top. Dots
    are coloured by the policy picked: the most picked ones get a colour, the rest
    grey. Returns every pick, with its pool."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    truth = cfg["truth"]
    pools = sel_cfg["pools"]  # pool name -> policy filter (as a figure's `policies`)
    p = pd.concat(
        [
            picks(
                select(df, spec, cfg), sel_cfg["estimators"], cfg["classes"], truth
            ).assign(pool=name)
            for name, spec in pools.items()
        ],
        ignore_index=True,
    )
    order = [e for e in [truth, *sel_cfg["estimators"]] if e in set(p["estimator"])]
    labels = {
        n: short_label(g.iloc[0])
        for n, g in learners(df, cfg["classes"]).groupby("policy")
    }
    # a colour for the most picked policies over the whole figure, grey for the rest
    top = p["policy"].value_counts().index[: len(COLOURS)]
    colour = {pol: COLOURS[i] for i, pol in enumerate(top)}
    clinician = df.loc[df["kind"] == "clinician", truth].mean()
    names = {truth: "truth (best on each seed)", **cfg["estimators"]}
    fig, axes = plt.subplots(
        1, len(pools), figsize=(5.2 * len(pools), 0.55 * len(order) + 1.6),
        sharex=True, squeeze=False, layout="constrained",
    )  # fmt: skip
    rng = np.random.default_rng(0)
    for ax, pool in zip(axes.flat, pools, strict=True):
        for i, est in enumerate(order):
            g = p[(p["pool"] == pool) & (p["estimator"] == est)]
            y = i + rng.uniform(-0.18, 0.18, len(g))
            c = [colour.get(pol, COPY_COLOUR) for pol in g["policy"]]
            ax.scatter(g[truth], y, s=22, c=c, alpha=0.8, lw=0, zorder=2)
            ax.scatter(
                g[truth].median(), i, s=90, marker="|", color=INK, linewidths=2,
                zorder=3,
            )  # fmt: skip
        ax.axvline(clinician, color=MUTED, ls=":", lw=1, zorder=1)
        ax.set_yticks(range(len(order)), [names.get(e, e) for e in order], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(pool, fontsize=9, color=INK)
        ax.set_xlabel(f"true {truth} of the policy picked", fontsize=8, color=MUTED)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(labelsize=8, colors=MUTED)
    handles = [
        Line2D([], [], ls="", marker="o", color=colour[pol], ms=6, label=labels[pol])
        for pol in top
    ]
    handles.append(
        Line2D([], [], ls="", marker="o", color=COPY_COLOUR, ms=6, label="other")
    )
    handles.append(
        Line2D([], [], ls="", marker="|", color=INK, ms=10, mew=2, label="median")
    )
    handles.append(
        Line2D([], [], ls=":", color=MUTED, lw=1, label="clinician's true mortality")
    )
    fig.legend(
        handles=handles, loc="outside lower center", ncol=len(handles),
        frameon=False, fontsize=8, title="policy picked", title_fontsize=8,
    )  # fmt: skip
    _footnote(fig, sel_cfg.get("note"))
    _title(fig, sel_cfg["question"], sel_cfg.get("subtitle", ""))
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return p


def _label_clusters(
    ax, tops: list[tuple[float, float, str]], twin: float = 0.06, same: float = 0.012
) -> None:
    """A vertical label above each cluster, at its median x. Two clusters with the same
    name within `twin` in x (a policy and its twin on the other states: the marker fill
    tells them apart) share one label, as do two names within `same` ('CQL 4 h, BC 4
    h')."""
    merged: list[list] = []
    for x, top, text in sorted(tops):
        near = [
            m for m in merged
            if (text in m[2] and abs(x - m[0]) < twin) or abs(x - m[0]) < same
        ]  # fmt: skip
        if near:
            m = near[0]
            m[0], m[1] = (m[0] + x) / 2, max(m[1], top)
            if text not in m[2]:
                m[2].append(text)
        else:
            merged.append([x, top, [text]])
    for x, top, texts in merged:
        ax.text(
            x, top + 0.02, ", ".join(texts), rotation=90, fontsize=6.5, color=INK,
            ha="center", va="bottom",
        )  # fmt: skip
    ax.set_ylim(top=ax.get_ylim()[1] * 1.25)  # room for the labels


def diagnostics_figure(df, diag_cfg, cfg, path: Path) -> None:
    """|estimate - truth| against a warning sign, one dot per policy and seed."""
    import matplotlib.pyplot as plt

    d = select(df, diag_cfg.get("policies", "all"), cfg)
    style = _style(d, cfg["classes"])
    panels = [p for p in diag_cfg["panels"] if p[0] in d and p[1] in d]
    # cluster names without the timing (the marker fill shows it) or the constraint
    # unless it is missing: 'FQI 4 h', 'FQI 4 h no support', 'CQL 4 h'
    labels = {n: short_label(g.iloc[0], timing=False) for n, g in d.groupby("policy")}
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(3.8 * len(panels), 4.1),
        squeeze=False,
        layout="constrained",
    )
    for ax, (est, diag, label, log, *named) in zip(axes.flat, panels, strict=True):
        ok = d.dropna(subset=[est, diag])
        tops = []  # (x, top of the cluster, label) per policy
        for name, g in ok.groupby("policy"):
            colour, marker, hollow = style[name]
            err = (g[est] - g[cfg["truth"]]).abs()
            ax.scatter(
                g[diag], err, s=14, marker=marker,
                facecolors="none" if hollow else colour, edgecolors=colour,
                alpha=0.6, linewidths=0.8,
            )  # fmt: skip
            tops.append((g[diag].median(), err.max(), labels[name]))
        if named and named[0]:  # each policy's seeds form one cluster: name it
            _label_clusters(ax, tops)
        if len(named) > 1:  # a threshold on the sign: a line, and fewer ticks
            from matplotlib.ticker import MaxNLocator

            ax.axvline(named[1], color=MUTED, lw=0.8, ls="--", zorder=0)
            ax.xaxis.set_major_locator(MaxNLocator(5))
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(label, fontsize=8, color=MUTED)
        ax.set_ylabel(f"|estimate - true {cfg['truth']}|", fontsize=8, color=MUTED)
        ax.set_title(cfg["estimators"].get(est, est), fontsize=9, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8, colors=MUTED)
    _legend(fig, style, d)
    _footnote(fig, diag_cfg.get("note"))
    _title(fig, diag_cfg["question"], diag_cfg.get("subtitle", ""))
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


# One-hue ramp (reference palette, blue 250/400/550/700) for ordered settings: light to
# dark follows the order of the figure's columns.
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
MIN_SEEDS = 5  # fewer seeds with a value: dots only, no median marker


def variant_figure(
    df, fig_cfg, cfg, path: Path
) -> tuple[list[dict[str, Any]], list[pd.DataFrame]]:
    """One panel per policy, the estimator settings along x, the error on y: each
    seed's estimate minus that seed's truth, so 0 (dashed) is exactly right in every
    panel. Dotted: the clinician's logged mortality minus the truth, the error of an
    estimator that ignores the policy. Seeds as dots, median and middle half of seeds
    as the marker; fewer than MIN_SEEDS with a value, dots only."""
    import matplotlib.pyplot as plt

    d = select(df, fig_cfg["policies"], cfg)
    cols = [c for c in fig_cfg["panels"] if c in d]
    ticks = fig_cfg.get("ticks", [cfg["estimators"].get(c, c) for c in cols])
    labels, note = figure_labels(d)
    truth, base = cfg["truth"], cfg["logged"]
    meta = d.drop_duplicates("policy").set_index("policy")
    copy = meta.apply(_is_copy, axis=1)
    # learners in class order, the clinician copy last
    order = sorted(
        meta.index, key=lambda p: (copy[p], cfg["classes"].index(meta.loc[p, "kind"]))
    )
    if fig_cfg.get("ordered"):  # a scale: light to dark in the order of the columns
        colours = RAMP[-len(cols) :] if len(cols) <= len(RAMP) else RAMP
    else:  # unordered settings: the x position names them, one colour
        colours = [COLOURS[0]] * len(cols)
    fig, axes = plt.subplots(
        1, len(order), figsize=(max(2.9, 0.7 * len(cols)) * len(order), 3.6),
        sharey=True,
        squeeze=False, layout="constrained",
    )  # fmt: skip
    rng = np.random.default_rng(0)
    for ax, name in zip(axes.flat, order, strict=True):
        g = d[d["policy"] == name]
        ax.axhline(0, color=INK, lw=1, ls="--", zorder=0)
        if base in g:
            ax.axhline((g[base] - g[truth]).median(), color=MUTED, lw=1, ls=":")
        names = list(ticks)
        for i, (col, colour) in enumerate(zip(cols, colours, strict=False)):
            err = (g[col] - g[truth]).dropna()
            if len(err) < len(g):  # the count goes under the tick: no value is a result
                names[i] = f"{ticks[i]}\n{len(err)}/{len(g)}"
            if err.empty:
                continue
            x = i + rng.uniform(-0.15, 0.15, len(err))
            ax.scatter(x, err, s=14, color=colour, alpha=0.55, lw=0, zorder=1)
            if len(err) < MIN_SEEDS:  # too few seeds for a median to mean anything
                continue
            lo, mid, hi = err.quantile([0.25, 0.5, 0.75])
            ax.plot([i, i], [lo, hi], color=colour, lw=2.5, zorder=2)
            ax.scatter(
                i, mid, s=60, color=colour, edgecolors=INK, linewidths=1.0, zorder=3
            )
        ax.set_xticks(range(len(cols)), names, fontsize=8)
        ax.set_xlim(-0.6, len(cols) - 0.4)
        ax.set_title(
            f"{labels[name]} (truth {g[truth].median():.2f})", fontsize=9, color=INK
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8, colors=MUTED)
    first = axes.flat[0]
    first.set_ylabel("estimate error", fontsize=8, color=MUTED)
    if "error_range" in cfg:  # one scale across figures 5-7, so spreads compare
        lo, hi = cfg["error_range"]
        errs = pd.concat([d[c] - d[truth] for c in cols]).dropna()
        if errs.min() < lo or errs.max() > hi:
            print(f"warning: {fig_cfg['name']} has errors outside error_range")
        first.set_ylim(lo, hi)
    g0 = d[d["policy"] == order[0]]
    if base in g0:
        first.text(
            -0.55, (g0[base] - g0[truth]).median(), "clinician, logged", fontsize=7,
            color=MUTED, va="bottom",
        )  # fmt: skip
    _footnote(fig, fig_cfg.get("note"))
    _title(fig, fig_cfg["question"], fig_cfg.get("subtitle", note))
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    rows, tables = [], []
    for col in cols:
        rows.append(
            {"figure": fig_cfg["name"], "estimator": col, **accuracy(d, col, truth)}
        )
        pp = per_policy(d, col, truth).rename(index=labels)
        tables.append(pp.assign(figure=fig_cfg["name"], estimator=col))
    return rows, tables


def randomness_table(df: pd.DataFrame, fig_cfg, cfg) -> pd.DataFrame:
    """Per clinician randomness, policy and estimator: seeds with a value, the median
    truth, the median and middle half of the error (estimate minus that seed's
    truth), the RMSE, and the median effective sample size of a weighted estimate.

    The policies are the best of each class at the `reference` level (and the
    control), followed by name through the other levels: each level retrains them on
    its own logs, so a name is the same recipe, not the same fitted policy.
    """
    truth = cfg["truth"]
    ref = df[df["clinician_eps"] == fig_cfg["reference"]]
    names = list(dict.fromkeys(select(ref, fig_cfg["policies"], cfg)["policy"]))
    d = df[df["policy"].isin(names)]
    rows = []
    for (eps, name), g in d.groupby(["clinician_eps", "policy"], sort=True):
        for est in fig_cfg["panels"]:
            if est not in g:
                continue
            err = (g[est] - g[truth]).dropna()
            ess = g[f"{est}_ess"].median() if f"{est}_ess" in g else np.nan
            rows.append(
                {
                    "clinician_eps": eps, "policy": name, "estimator": est,
                    "seeds": len(err), "of": len(g), "truth": g[truth].median(),
                    "error": err.median(), "error_q1": err.quantile(0.25),
                    "error_q3": err.quantile(0.75),
                    "rmse": float(np.sqrt((err**2).mean())) if len(err) else np.nan,
                    "ess": ess,
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def randomness_figure(df, fig_cfg, cfg, path: Path) -> pd.DataFrame:
    """One row per estimator, one column per policy, the clinician's randomness along
    x, the error on y (each seed's estimate minus that seed's truth; 0, dashed, is
    exactly right). Dotted, per level: the clinician's logged mortality minus the
    truth, the error of an estimator that ignores the policy. Seeds as dots, median
    and middle half as the marker (fewer than MIN_SEEDS with a value: dots only).
    Under each level the policy's median truth there; over it the median effective
    sample size of a weighted estimate. Returns `randomness_table`."""
    import matplotlib.pyplot as plt

    table = randomness_table(df, fig_cfg, cfg)
    truth, base = cfg["truth"], cfg["logged"]
    d = df[df["policy"].isin(set(table["policy"]))]
    levels = sorted(d["clinician_eps"].unique())
    cols = [c for c in fig_cfg["panels"] if c in d]
    labels, note = figure_labels(d)
    meta = d.drop_duplicates("policy").set_index("policy")
    copy = meta.apply(_is_copy, axis=1)
    order = sorted(
        meta.index, key=lambda p: (copy[p], cfg["classes"].index(meta.loc[p, "kind"]))
    )
    colours = RAMP[-len(levels) :] if len(levels) <= len(RAMP) else RAMP
    fig, axes = plt.subplots(
        len(cols), len(order), figsize=(2.9 * len(order), 3.1 * len(cols)),
        sharey=True, squeeze=False, layout="constrained",
    )  # fmt: skip
    lo, hi = cfg.get("error_range", (None, None))
    rng = np.random.default_rng(0)
    for r, col in enumerate(cols):
        for ax, name in zip(axes[r], order, strict=True):
            ax.axhline(0, color=INK, lw=1, ls="--", zorder=0)
            ticks = []
            for i, (eps, colour) in enumerate(zip(levels, colours, strict=False)):
                g = d[(d["policy"] == name) & (d["clinician_eps"] == eps)]
                ticks.append(f"{eps:.0%}\ntruth {g[truth].median():.2f}")
                if base in g:  # this level's clinician, as an estimate of the policy
                    ref = (g[base] - g[truth]).median()
                    ax.plot([i - 0.35, i + 0.35], [ref, ref], color=MUTED, lw=1, ls=":")
                err = (g[col] - g[truth]).dropna()
                if len(err) < len(g):  # no value is a result: the count goes on top
                    ticks[-1] += f"\n{len(err)}/{len(g)}"
                if err.empty:
                    continue
                x = i + rng.uniform(-0.15, 0.15, len(err))
                ax.scatter(x, err, s=14, color=colour, alpha=0.55, lw=0, zorder=1)
                if f"{col}_ess" in g and hi is not None:
                    ax.text(
                        i, hi, f"ESS {g[f'{col}_ess'].median():.1f}", fontsize=7,
                        color=MUTED, ha="center", va="top",
                    )  # fmt: skip
                if len(err) < MIN_SEEDS:
                    continue
                q1, mid, q3 = err.quantile([0.25, 0.5, 0.75])
                ax.plot([i, i], [q1, q3], color=colour, lw=2.5, zorder=2)
                ax.scatter(
                    i, mid, s=60, color=colour, edgecolors=INK, linewidths=1.0, zorder=3
                )
            ax.set_xticks(range(len(levels)), ticks, fontsize=8)
            ax.set_xlim(-0.6, len(levels) - 0.4)
            if r == 0:
                ax.set_title(labels[name], fontsize=9, color=INK)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8, colors=MUTED)
        axes[r, 0].set_ylabel(
            f"{cfg['estimators'].get(col, col)}\nestimate error",
            fontsize=8,
            color=MUTED,
        )
    if lo is not None:  # the scale of figures 5-7, so spreads compare
        errs = pd.concat([d[c] - d[truth] for c in cols]).dropna()
        if errs.min() < lo or errs.max() > hi:
            print(f"warning: {fig_cfg['name']} has errors outside error_range")
        axes[0, 0].set_ylim(lo, hi)
    for ax in axes[-1]:
        ax.set_xlabel("clinician's share of random actions", fontsize=8, color=MUTED)
    _footnote(fig, fig_cfg.get("note"))
    _title(fig, fig_cfg["question"], fig_cfg.get("subtitle", note))
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return table.assign(policy=table["policy"].map(labels))


def make_randomness(cfg: dict[str, Any], out: Path) -> pd.DataFrame | None:
    """The randomness figure of `cfg` and its table (`<name>.csv`) into `out`, from the
    figure's own `runs`; None, with a line saying why, until runs exist at two levels
    including the reference. Prints the seeds found per level: a level short of seeds
    is a run that is missing or ran at another level than its name says."""
    fig_cfg = cfg["randomness"]
    df = add_derived(load(fig_cfg["runs"]), cfg.get("derived", {}))
    seeds = df.groupby("clinician_eps")["seed"].nunique()
    print("seeds per clinician randomness:", seeds.to_dict())
    if len(seeds) < 2 or fig_cfg["reference"] not in seeds.index:
        print(
            f"{fig_cfg['name']} skipped: needs runs at the reference and another level"
        )
        return None
    out.mkdir(parents=True, exist_ok=True)
    table = randomness_figure(df, fig_cfg, cfg, out / f"{fig_cfg['name']}.png")
    table.to_csv(out / f"{fig_cfg['name']}.csv", index=False, float_format="%.3f")
    return table


def make_all(df: pd.DataFrame, cfg: dict[str, Any], out: Path) -> pd.DataFrame:
    """Every figure of `cfg` into `out`; returns the accuracy of every scatter panel."""
    out.mkdir(parents=True, exist_ok=True)
    df = add_derived(df, cfg.get("derived", {}))
    rows, tables = [], []
    for f in cfg["figures"]:
        draw = variant_figure if f.get("layout") == "variants" else scatter_figure
        r, t = draw(df, f, cfg, out / f"{f['name']}.png")
        rows, tables = rows + r, tables + t
    sel = cfg["selection"]
    p = selection_figure(df, sel, cfg, out / f"{sel['name']}.png")
    p.to_csv(out / f"{sel['name']}.csv", index=False)
    diag = cfg["diagnostics"]
    diagnostics_figure(df, diag, cfg, out / f"{diag['name']}.png")
    acc = pd.DataFrame(rows)
    acc.to_csv(out / "accuracy.csv", index=False)
    pd.concat(tables).rename_axis("policy").reset_index().to_csv(
        out / "per_policy.csv", index=False, float_format="%.3f"
    )
    return acc
