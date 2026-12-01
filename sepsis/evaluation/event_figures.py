"""Figures and tables for the event clock and its ablation, one question per figure.

    from sepsis.evaluation import event_figures
    event_figures.make_event(cfg, out)       # cfg: configs/sim/event_figures.yaml
    event_figures.make_ablation(cfg, out)

`make_event` draws any part of a config laid out like `event` (runs, policies, a truth
and an estimates figure); the poster figures (`poster_figures`) use it for their cast.

* `12-event-truth`: the true mortality of each policy, window policies above
  event-clock ones. A dot per seed, the marker its median with the middle half of the
  seeds; on the right the median, and the change from the clinician on the same seed
  and patients (paired) with how many seeds are lower.
* `13-event-estimates`: truth on x, estimate on y, as the Q2 scatters
  (`ope_figures`), each policy scored on its own table (`own` in the config).
* `14-event-ablation`: left, the 2 x 2 of clock by vasopressor coding, lines that are
  not parallel meaning the two interact; right, each single change as a paired
  difference in true mortality.

Each figure has its table next to it (`<name>.csv`). Colour is the clock a policy
decides on, the same hue in every figure; shape is the learner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sepsis.evaluation import ope_figures as base
from sepsis.evaluation import results

CLOCK_COLOUR = dict(zip(("window", "event", "mpc"), base.COLOURS, strict=True))
# What the policy did, in the tables; the echo where 05_ope_rescore.py wrote it.
OUTCOMES = ("fluid_l", "vaso_mean", "hypo_hours", "echo_before")


def groups(part: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """How a part's policies are grouped in its figures: group -> (heading, colour),
    in display order. By default the clocks (`clocks`), in their fixed colours. A part
    may group otherwise with `groups: {name: {title, colour}}` and a `group` on each
    policy, e.g. by policy family; `colour` is a position in the palette or `neutral`,
    the grey of the clinician. The clock still says which table scores a policy."""
    if "groups" not in part:
        return {c: (text, CLOCK_COLOUR[c]) for c, text in part["clocks"].items()}
    return {
        name: (
            g["title"],
            base.COPY_COLOUR if g["colour"] == "neutral" else base.COLOURS[g["colour"]],
        )
        for name, g in part["groups"].items()
    }


def group_of(policy: dict[str, str]) -> str:
    """The group a listed policy is drawn in: its `group`, or else its clock."""
    return policy.get("group", policy["clock"])


def load_runs(patterns: str | list[str]) -> pd.DataFrame | None:
    """The rows of the run folders matching `patterns`, with the columns of their
    `rescore.jsonl` where there is one; None if there are no runs yet."""
    folders = base.run_folders(patterns)
    return base.add_rescore(results.load(folders), folders) if folders else None


def annotate(
    df: pd.DataFrame, policies: list[dict[str, str]], own: dict[str, dict[str, str]]
) -> pd.DataFrame:
    """Adds each listed policy's `label`, `clock` and `mark`, and the `own` columns:
    a policy's estimate on the table of its own clock (and its effective sample
    size, `<column>_ess`). Policies not listed keep NaN there."""
    df = df.copy()
    by_name = {p["policy"]: p for p in policies}
    for key in ("label", "clock", "mark"):
        df[key] = df["policy"].map({n: p[key] for n, p in by_name.items()})
    for col, sources in own.items():
        for suffix in ("", "_ess"):
            df[col + suffix] = np.nan
            for clock, source in sources.items():
                rows = df["clock"] == clock
                if source + suffix in df:
                    df.loc[rows, col + suffix] = df.loc[rows, source + suffix]
    return df


def with_extra(
    df: pd.DataFrame, extra: dict[str, Any] | list[dict[str, Any]] | None
) -> pd.DataFrame:
    """`df` with the `extra` policies taken from other runs on the same seeds (the
    same test patients); several run sets as a list. A policy `df` already has under
    that name is replaced, so a run's row can be swapped for the same recipe run with
    other settings; with `rename: {policy: new name}` it comes in under the new name
    and both are kept."""
    for one in [extra] if isinstance(extra, dict) else extra or []:
        more = load_runs(one["runs"])
        if more is None:
            continue
        keep = more["policy"].isin(one["policies"]) & more["seed"].isin(df["seed"])
        more = more[keep].replace({"policy": one.get("rename", {})})
        df = pd.concat(
            [df[~df["policy"].isin(set(more["policy"]))], more], ignore_index=True
        )
    return df


def load_event(cfg: dict[str, Any], part: str = "event") -> pd.DataFrame | None:
    """The runs of a part of the config (`event`, or one like it) with their `extra` policies
    (`with_extra`) and the config's `derived` columns (`ope_figures.add_derived`),
    annotated; None until the runs exist."""
    ev = cfg[part]
    df = load_runs(ev["runs"])
    if df is None:
        return None
    df = base.add_derived(with_extra(df, ev.get("extra")), cfg.get("derived", {}))
    return annotate(df, ev["policies"], cfg["own"])


def load_ablation(cfg: dict[str, Any]) -> pd.DataFrame | None:
    """The ablation runs with their `extra` policies (`with_extra`); None until the
    runs exist."""
    ab = cfg["ablation"]
    df = load_runs(ab["runs"])
    return None if df is None else with_extra(df, ab.get("extra"))


def paired(df: pd.DataFrame, a: str, b: str, col: str) -> pd.Series:
    """`col` of policy `b` minus that of policy `a`, per seed, over the seeds that
    have both: the same patients and charting noise, so the difference is the
    policies'."""
    wide = df[df["policy"].isin([a, b])].pivot_table(
        index="seed", columns="policy", values=col
    )
    if a not in wide or b not in wide:
        return pd.Series(dtype=float)
    return (wide[b] - wide[a]).dropna()


def truth_table(
    df: pd.DataFrame, cfg: dict[str, Any], names: list[str]
) -> pd.DataFrame:
    """Per policy: seeds, the mean, SD and median of the true mortality, its paired
    change from the clinician (mean, and seeds where it is lower), and what the
    policy did on average (`OUTCOMES`)."""
    truth, clinician = cfg["truth"], cfg["clinician"]
    rows = []
    for name in names:
        g = df[df["policy"] == name]
        if g.empty:
            continue
        v = g[truth]
        diff = paired(df, clinician, name, truth)
        row = {
            "policy": name, "seeds": len(v), "mean": v.mean(), "sd": v.std(),
            "median": v.median(), "q1": v.quantile(0.25), "q3": v.quantile(0.75),
            "vs_clinician": diff.mean() if name != clinician else np.nan,
            "lower": int((diff < 0).sum()) if name != clinician else np.nan,
        }  # fmt: skip
        rows.append(row | {c: g[c].mean() for c in OUTCOMES if c in g})
    return pd.DataFrame(rows)


def estimate_table(
    df: pd.DataFrame, cfg: dict[str, Any], names: list[str], cols: list[str]
) -> pd.DataFrame:
    """Per policy and estimator: seeds with a value, the median truth and estimate,
    the median and middle half of the error (estimate minus that seed's truth), the
    RMSE, the median effective sample size of a weighted estimate, and the share of
    seeds where the estimate is on the truth's side of the clinician's logged
    mortality (`right_side`: better called better, worse called worse)."""
    truth, logged = cfg["truth"], cfg["logged"]
    rows = []
    for name in names:
        g = df[df["policy"] == name]
        for col in cols:
            ok = g.dropna(subset=[col])
            if g.empty or ok.empty:
                continue
            err = ok[col] - ok[truth]
            ess = ok[f"{col}_ess"].median() if f"{col}_ess" in ok else np.nan
            side = (
                ((ok[col] < ok[logged]) == (ok[truth] < ok[logged])).mean()
                if logged in ok
                else np.nan
            )
            rows.append(
                {
                    "policy": name, "estimator": col, "seeds": len(ok), "of": len(g),
                    "truth": ok[truth].median(), "estimate": ok[col].median(),
                    "error": err.median(), "error_q1": err.quantile(0.25),
                    "error_q3": err.quantile(0.75),
                    "rmse": float(np.sqrt((err**2).mean())), "ess": ess,
                    "right_side": side,
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def steps_table(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Per step of the ablation: seeds with both policies, the mean, median and
    middle half of the paired change in true mortality (`to` minus `from`), and the
    seeds where it is lower."""
    rows = []
    for step in cfg["ablation"]["steps"]:
        d = paired(df, step["from"], step["to"], cfg["truth"])
        if d.empty:
            continue
        rows.append(
            {
                "step": step["label"], "from": step["from"], "to": step["to"],
                "seeds": len(d), "mean": d.mean(), "median": d.median(),
                "q1": d.quantile(0.25), "q3": d.quantile(0.75),
                "lower": int((d < 0).sum()),
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def _pyplot() -> Any:
    """pyplot on a backend that draws to files: these figures never open a window,
    and a windowing backend fails where there is no display."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _strip(ax, values, y, colour, marker, min_seeds, rng, horizontal=True) -> None:
    """A dot per seed around position `y`, and, with enough seeds, the median with
    the middle half of the seeds."""
    v = np.asarray(values, float)
    jitter = y + rng.uniform(-0.13, 0.13, len(v)) if len(v) > 1 else np.full(len(v), y)
    xy = (v, jitter) if horizontal else (jitter, v)
    big = len(v) < min_seeds  # few seeds: the dots are the result, so they are larger
    ax.scatter(
        *xy, s=34 if big else 14, marker=marker, color=colour, lw=0, zorder=2,
        alpha=0.9 if big else 0.5,
    )  # fmt: skip
    if big:
        return
    q1, mid, q3 = np.quantile(v, [0.25, 0.5, 0.75])
    span, at = ([q1, q3], [y, y]) if horizontal else ([y, y], [q1, q3])
    ax.plot(span, at, color=colour, lw=2.5, zorder=3, solid_capstyle="round")
    centre = (mid, y) if horizontal else (y, mid)
    ax.scatter(
        *centre, s=64, marker=marker, color=colour, edgecolors=base.INK, lw=1.0, zorder=4
    )  # fmt: skip


def _plain(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, colors=base.MUTED)


def _columns(ax, y, cells, at, colour, size, va="center") -> None:
    """The numbers of a row, right of the plot, in columns starting at `at` (in
    widths of the plot)."""
    for x, text in zip(at, cells, strict=True):
        ax.text(
            x, y, text, transform=ax.get_yaxis_transform(), fontsize=size,
            color=colour, va=va, linespacing=1.15,
        )  # fmt: skip


def _rows_axis(ax, headings: list[bool] | None = None) -> None:
    """A y axis whose ticks are row names: no spine or tick marks, names in ink,
    a group's heading in bold."""
    ax.spines["left"].set_visible(False)
    _plain(ax)
    ax.tick_params(axis="y", length=0, labelsize=8.5)
    labels = ax.get_yticklabels()
    for tick, bold in zip(labels, headings or [False] * len(labels), strict=True):
        tick.set_color(base.INK)
        if bold:
            tick.set_fontweight("bold")


# Where a label may sit around its marker, the preferred side first:
# (right, up, horizontal anchor, vertical anchor).
_SIDES = (
    (1, 0, "left", "center"), (-1, 0, "right", "center"), (0, 1, "center", "bottom"),
    (0, -1, "center", "top"), (1, 1, "left", "bottom"), (1, -1, "left", "top"),
    (-1, 1, "right", "bottom"), (-1, -1, "right", "top"),
)  # fmt: skip


def _label_near(
    ax, means: pd.DataFrame, labels: dict[str, str], colours: dict[str, str]
) -> None:
    """A label right next to each median marker, with no leader line: on the side of
    its marker where it covers the least of the other markers, the spread bars, the
    other labels and, counted for less, the panel's reference lines; the earlier side
    of `_SIDES` on a tie. A label may run a little past the panel's right edge. Call
    it once the figure is complete, since it measures the labels in pixels."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72  # pixels per point
    to = ax.transData.transform
    frame = ax.get_window_extent(renderer)
    r = 5.5 * px  # a marker's half-size
    # where a label may be: the panel, the labels' own margin, and some way to the right
    edge = 3 * px
    room = (frame.x0 - edge, frame.y0 - edge, frame.x1 + 34 * px, frame.y1 + edge)
    # the panel's lines (the diagonal, the clinician's level), as small boxes along them
    faint = []
    for line in ax.lines:
        xs, ys = line.get_xdata(), line.get_ydata()
        if len(xs) != 2:
            continue
        ends = np.column_stack([xs, ys]).astype(float)
        (x0, y0), (x1, y1) = line.get_transform().transform(ends)
        steps = int(max(abs(x1 - x0), abs(y1 - y0)) / (3 * px)) + 1
        for t in np.linspace(0, 1, steps):
            x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            faint.append((x - 2 * px, y - 2 * px, x + 2 * px, y + 2 * px))
    centres, size, solid = {}, {}, []
    for name, m in means.iterrows():
        cx, cy = to((m["tx"], m["ty"]))
        centres[name] = (cx, cy)
        probe = ax.text(0, 0, labels[name], fontsize=7)
        box = probe.get_window_extent(renderer)
        size[name] = (box.width + edge, box.height + edge)  # with a margin
        probe.remove()
        x0, x1 = to((m["xlo"], m["ty"]))[0], to((m["xhi"], m["ty"]))[0]
        y0, y1 = to((m["tx"], m["ylo"]))[1], to((m["tx"], m["yhi"]))[1]
        solid += [
            (cx - r, cy - r, cx + r, cy + r),
            (x0, cy - 2.5 * px, x1, cy + 2.5 * px),
            (cx - 2.5 * px, y0, cx + 2.5 * px, y1),
        ]

    def box_of(name: str, side: int) -> tuple[float, float, float, float]:
        right, up, _, _ = _SIDES[side]
        (cx, cy), (w, h) = centres[name], size[name]
        gap = r + (2.5 if right and up else 3.5) * px
        x = cx + right * gap - (w if right < 0 else w / 2 if right == 0 else 0)
        y = cy + up * gap - (h if up < 0 else h / 2 if up == 0 else 0)
        return x, y, x + w, y + h

    def covered(a, b) -> float:
        return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0.0, min(a[3], b[3]) - max(a[1], b[1])
        )

    names, sides = list(means.index), range(len(_SIDES))
    boxes = {(n, s): box_of(n, s) for n in names for s in sides}
    # what a label covers on a side whatever the other labels do
    alone = {}
    for (n, s), b in boxes.items():
        area = (b[2] - b[0]) * (b[3] - b[1])
        alone[n, s] = (
            sum(covered(b, o) for o in solid)
            + 0.1 * sum(covered(b, o) for o in faint)
            + 10 * (area - covered(b, room))  # a label must stay in its room
            + 1e-3 * s
        )

    def cost(n: str, s: int, chosen: dict[str, int]) -> float:
        others = (boxes[m, t] for m, t in chosen.items() if m != n)
        return alone[n, s] + 2 * sum(covered(boxes[n, s], o) for o in others)

    # Each label in turn takes its best side given the others, until none moves. That
    # can stop with two labels in each other's way, so it is tried from many starts
    # and the layout covering least is kept.
    rng = np.random.default_rng(0)
    best, least = dict.fromkeys(names, 0), np.inf
    for start in range(60):
        chosen = {n: int(rng.integers(len(_SIDES))) if start else 0 for n in names}
        for _ in range(8):
            before = dict(chosen)
            for n in rng.permutation(names):
                chosen[n] = min(sides, key=lambda s, n=n: cost(n, s, chosen))
            if chosen == before:
                break
        total = sum(alone[n, s] + cost(n, s, chosen) for n, s in chosen.items()) / 2
        if total < least:
            best, least = dict(chosen), total
    chosen = best
    for name, side in chosen.items():
        right, up, ha, va = _SIDES[side]
        gap = 5.5 + (2.5 if right and up else 3.5)
        text = ax.annotate(
            labels[name], (means.loc[name, "tx"], means.loc[name, "ty"]),
            xytext=(right * gap, up * gap), textcoords="offset points", ha=ha, va=va,
            fontsize=7, color=colours.get(name, base.INK), zorder=5,
        )  # fmt: skip
        text.set_in_layout(False)


def truth_figure(
    df: pd.DataFrame, cfg: dict[str, Any], path: Path, part: str = "event"
) -> pd.DataFrame:
    """One row per policy, the true mortality on x; returns `truth_table`."""
    plt = _pyplot()

    ev, truth, clinician = cfg[part], cfg["truth"], cfg["clinician"]
    listed = [
        p
        for p in ev["policies"]
        if p.get("truth", True) and (df["policy"] == p["policy"]).any()
    ]
    table = truth_table(df, cfg, [clinician] + [p["policy"] for p in listed])
    stats = table.set_index("policy")
    # rows from the top: the clinician, then each clock's heading and its policies
    rows: list[tuple[str, str | None, str, str]] = [
        ("Clinician, as logged", clinician, base.COPY_COLOUR, "D")
    ]
    for group, (heading, colour) in groups(ev).items():
        members = [p for p in listed if group_of(p) == group]
        if members:
            rows.append((heading, None, base.INK, ""))
        rows += [(p["label"], p["policy"], colour, p["mark"]) for p in members]
    fig, ax = plt.subplots(figsize=(8.4, 0.42 * len(rows) + 1.3), layout="constrained")
    rng = np.random.default_rng(0)
    ref = stats.loc[clinician, "median"]
    ax.axvline(ref, color=base.MUTED, lw=1, ls=":", zorder=0)
    at = (1.03, 1.18, 1.40)  # median, change from the clinician, seeds lower
    for i, (_, name, colour, marker) in enumerate(rows):
        if name is None:
            continue
        y = len(rows) - 1 - i
        _strip(
            ax, df.loc[df["policy"] == name, truth], y, colour, marker,
            cfg["min_seeds"], rng,
        )  # fmt: skip
        s = stats.loc[name]
        cells = [f"{s['median']:.2f}", "", ""]
        if name != clinician:
            cells[1:] = (
                f"{s['vs_clinician']:+.2f}",
                f"{int(s['lower'])}/{int(s['seeds'])}",
            )
        _columns(ax, y, cells, at, base.INK, 8)
    heads = ["median", "change from\nthe clinician", "seeds\nlower"]
    _columns(ax, len(rows) - 0.45, heads, at, base.MUTED, 7, va="bottom")
    ax.set_yticks(range(len(rows) - 1, -1, -1), [r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(
        f"true mortality   (dotted: the clinician's median, {ref:.2f})",
        fontsize=8, color=base.MUTED,
    )  # fmt: skip
    ax.grid(axis="x", color=base.SHADE, lw=0.8, zorder=0)
    _rows_axis(ax, headings=[name is None for _, name, _, _ in rows])
    base._footnote(fig, ev["truth"].get("note"))
    base._title(fig, ev["truth"]["question"], _seeds(df, ev["truth"].get("subtitle")))
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return table


def estimates_figure(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    path: Path,
    part: str = "event",
    key: str = "estimates",
) -> pd.DataFrame:
    """One panel per estimator, truth on x and estimate on y; returns `estimate_table`.
    The figure is `cfg[part][key]`. With `dots: false` there, only each policy's
    median and middle half of seeds are drawn, for a figure of many policies. With
    `leaders: false`, each label sits next to its marker, with no leader line."""
    plt = _pyplot()
    from matplotlib.lines import Line2D

    ev, truth = cfg[part], cfg["truth"]
    spec = ev[key]
    lim = spec.get("scatter_range", cfg["scatter_range"])
    listed = [p for p in ev["policies"] if (df["policy"] == p["policy"]).any()]
    names = [p["policy"] for p in listed]
    panels = {c: t for c, t in spec["panels"].items() if df[c].notna().any()}
    table = estimate_table(df, cfg, names, list(panels))
    # the table has every policy; the scatter leaves out those marked `scatter: false`
    listed = [p for p in listed if p.get("scatter", True)]
    d = df[df["policy"].isin([p["policy"] for p in listed])]
    labels = {p["policy"]: p.get("short", p["label"]) for p in listed}
    logged = d[cfg["logged"]].median() if cfg["logged"] in d else None
    dots = spec.get("dots", True)
    # without dots a figure holds many policies: a label takes its family's colour
    shades = {name: colour for name, (_, colour) in groups(ev).items()}
    tints = None if dots else {p["policy"]: shades[group_of(p)] for p in listed}
    near = []  # with `leaders: false`: (panel, its medians), labelled at the end
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.3 * len(panels), 4.5), squeeze=False,
        layout="constrained",
    )  # fmt: skip
    for ax, (col, title) in zip(axes[0], panels.items(), strict=True):
        base._frame(ax, lim, logged)
        means = {}
        for p in listed:
            g = d[d["policy"] == p["policy"]].dropna(subset=[col])
            if g.empty:
                continue
            colour, few = shades[group_of(p)], len(g) < cfg["min_seeds"]
            if few or dots:
                ax.scatter(
                    g[truth], g[col], s=40 if few else 16, marker=p["mark"],
                    color=colour, alpha=0.9 if few else 0.55, lw=0, zorder=2,
                )  # fmt: skip
            tx = base._centre(g, truth, "median_iqr")
            ty = base._centre(g, col, "median_iqr")
            if not few:
                base._summary_mark(ax, tx, ty, colour, p["mark"], False, "median_iqr")
            means[p["policy"]] = {
                "tx": tx[0], "ty": ty[0], "xlo": tx[1], "xhi": tx[2], "ylo": ty[1],
                "yhi": ty[2],
            }  # fmt: skip
        frame = pd.DataFrame.from_dict(means, orient="index")
        if spec.get("leaders", True):
            base._label_means(ax, frame, labels, tints)
        else:
            near.append((ax, frame))
        ok = d[d[col].notna()]
        acc = base.accuracy(ok, col, truth)
        # a policy marked `ess: false` (a control that follows the clinician) is left
        # out of the title's range of effective sample sizes
        apart = [p["policy"] for p in listed if not p.get("ess", True)]
        if apart:
            rest = base.accuracy(ok[~ok["policy"].isin(apart)], col, truth)
            acc |= {k: rest[k] for k in ("ess_lo", "ess_hi")}
        ax.set_title(f"{title}\n{base._stats_line(acc)}", fontsize=9, color=base.INK)
        ax.set_xlabel("true mortality", fontsize=8, color=base.MUTED)
    axes[0, 0].set_ylabel("estimated mortality", fontsize=8, color=base.MUTED)
    handles = [
        Line2D([], [], ls="", marker="o", color=colour, ms=7, label=text)
        for text, colour in groups(ev).values()
    ]
    fig.legend(
        handles=handles, loc="outside lower center", ncol=min(len(handles), 4),
        frameon=False, fontsize=8,
    )  # fmt: skip
    base._footnote(fig, spec.get("note"))
    subtitle = _seeds(df, spec.get("subtitle")) if dots else spec.get("subtitle", "")
    base._title(fig, spec["question"], subtitle)
    for ax, frame in near:
        _label_near(ax, frame, labels, tints or {})
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return table


def ablation_figure(
    df: pd.DataFrame, cfg: dict[str, Any], path: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Left, the grid of clock by vasopressor coding; right, each single change as a
    paired difference. Returns the policies' `truth_table` and `steps_table`."""
    plt = _pyplot()

    ab, truth, clinician = cfg["ablation"], cfg["truth"], cfg["clinician"]
    grid, least = ab["grid"], cfg["min_seeds"]
    names = [clinician] + [n for n in dict.fromkeys(df["policy"]) if n != clinician]
    cells, steps = truth_table(df, cfg, names), steps_table(df, cfg)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.5, 4.6), width_ratios=[1, 1.25], layout="constrained"
    )
    rng = np.random.default_rng(0)

    # Left: a line per clock from one coding to the other
    actions = list(grid["actions"])
    ref = df.loc[df["policy"] == clinician, truth].median()
    left.axhline(ref, color=base.MUTED, lw=1, ls=":", zorder=0)
    for clock, text in grid["clocks"].items():
        colour, ends = CLOCK_COLOUR[clock], []
        for cell in grid["cells"]:
            v = df.loc[df["policy"] == cell["policy"], truth]
            if cell["clock"] != clock or v.empty:
                continue
            x = actions.index(cell["action"])
            _strip(left, v, x, colour, "o", least, rng, horizontal=False)
            ends.append((x, v.median()))
        if not ends:
            continue
        xs, ys = zip(*sorted(ends), strict=True)
        left.plot(xs, ys, color=colour, lw=2, zorder=1)
        left.text(
            xs[-1] + 0.22, ys[-1], f"{text}  {ys[-1]:.2f}", fontsize=8, color=base.INK,
            va="center",
        )  # fmt: skip
    left.set_xticks(range(len(actions)), list(grid["actions"].values()), fontsize=8.5)
    left.set_xlim(-0.4, len(actions) + 0.1)  # room for the lines' labels
    left.set_xlabel(grid["axis"], fontsize=8, color=base.MUTED)
    left.set_ylabel(
        f"true mortality   (dotted: the clinician's median, {ref:.2f})",
        fontsize=8, color=base.MUTED,
    )  # fmt: skip
    left.set_title("Clock by action coding, 7 features", fontsize=9, color=base.INK)
    left.grid(axis="y", color=base.SHADE, lw=0.8, zorder=0)
    _plain(left)
    left.tick_params(axis="x", labelsize=8.5, colors=base.INK, length=0)

    # Right: one row per single change
    right.axvline(0, color=base.INK, lw=1, ls="--", zorder=0)
    at = (1.03, 1.18)  # median, seeds lower
    for i, (_, step) in enumerate(steps.iterrows()):
        y = len(steps) - 1 - i
        d = paired(df, step["from"], step["to"], truth)
        _strip(right, d, y, base.MUTED, "o", least, rng)
        numbers = [f"{step['median']:+.3f}", f"{step['lower']}/{step['seeds']}"]
        _columns(right, y, numbers, at, base.INK, 8)
    heads = ["median", "seeds\nlower"]
    _columns(right, len(steps) - 0.45, heads, at, base.MUTED, 7, va="bottom")
    right.set_yticks(range(len(steps) - 1, -1, -1), list(steps["step"]))
    right.set_ylim(-0.6, len(steps) - 0.4)
    right.set_xlabel(
        "change in true mortality, same seed and patients (left of 0: fewer deaths)",
        fontsize=8, color=base.MUTED,
    )  # fmt: skip
    right.set_title("One change at a time", fontsize=9, color=base.INK)
    right.grid(axis="x", color=base.SHADE, lw=0.8, zorder=0)
    _rows_axis(right)
    base._footnote(fig, ab["figure"].get("note"))
    base._title(fig, ab["figure"]["question"], _seeds(df, ab["figure"].get("subtitle")))
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return cells, steps


def _seeds(df: pd.DataFrame, subtitle: str | None) -> str:
    """The subtitle with the number of seeds, which is part of how to read a dot."""
    n = df["seed"].nunique()
    count = f"{n} seed{'s' if n != 1 else ''}, a dot each"
    return f"{subtitle}; {count}" if subtitle else count


def make_event(
    cfg: dict[str, Any], out: Path, part: str = "event"
) -> dict[str, pd.DataFrame] | None:
    """The figures of a part of the config (`event`, or a part laid out like it) and
    their tables into `out`: the truth and the estimates. None, with a line saying so,
    until the runs exist."""
    df = load_event(cfg, part)
    ev = cfg[part]
    if df is None:
        print(f"{part} skipped: no run folder matches {ev['runs']}")
        return None
    missing = [
        p["policy"] for p in ev["policies"] if p["policy"] not in set(df["policy"])
    ]
    if missing:
        print(f"{part}: not in the runs, left out:", missing)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{part}: {df['seed'].nunique()} seeds")
    name = ev["truth"]["name"]
    tables = {name: truth_figure(df, cfg, out / f"{name}.png", part)}
    name = ev["estimates"]["name"]
    tables[name] = estimates_figure(df, cfg, out / f"{name}.png", part)
    _save(tables, out)
    return tables


def make_ablation(cfg: dict[str, Any], out: Path) -> dict[str, pd.DataFrame] | None:
    """The ablation figure and its two tables into `out`; None, with a line saying
    so, until the runs exist."""
    ab = cfg["ablation"]
    df = load_ablation(cfg)
    if df is None:
        print(f"ablation skipped: no run folder matches {ab['runs']}")
        return None
    out.mkdir(parents=True, exist_ok=True)
    print(f"ablation: {df['seed'].nunique()} seeds")
    name = ab["figure"]["name"]
    cells, steps = ablation_figure(df, cfg, out / f"{name}.png")
    tables = {name: cells, f"{name}-steps": steps}
    _save(tables, out)
    return tables


def _save(tables: dict[str, pd.DataFrame], out: Path) -> None:
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.3f")
