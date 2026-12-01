"""The three poster figures, one per result set of the team story, drawn from the same
runs as the analysis ones (`ope_figures`, `event_figures`).

    from sepsis.evaluation import poster_figures
    poster_figures.make_poster(cfg, out)   # cfg: configs/sim/poster_figures.yaml

* `1-truth`: the true mortality of each policy, learners then planners.
* `2-decisions`: one learner, one design decision at a time, as a paired change in
  true mortality.
* `3-estimates`: truth against estimate for the cast of figure 1, the clinician copy
  and two harmful changes of figure 2.

One default recipe per policy, one unit (true mortality) and one colour per kind of
policy across the three; the config says how.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sepsis.evaluation import event_figures
from sepsis.evaluation import ope_figures as base


def load_decisions(cfg: dict[str, Any]) -> pd.DataFrame | None:
    """The runs of the decisions figure with their `extra` policies; None until the
    runs exist."""
    d = cfg["decisions"]
    df = event_figures.load_runs(d["runs"])
    return None if df is None else event_figures.with_extra(df, d.get("extra"))


def decisions_table(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Per step of every section: seeds with both policies, the median true mortality
    of `from` and of `to`, the mean, median and middle half of the paired change (`to`
    minus `from`, same seed and patients), and the seeds where it is lower."""
    truth = cfg["truth"]
    rows = []
    for section in cfg["decisions"]["sections"]:
        for step in section["steps"]:
            d = event_figures.paired(df, step["from"], step["to"], truth)
            if d.empty:
                continue
            seeds = df["seed"].isin(d.index)
            level = df[seeds].groupby("policy")[truth].median()
            rows.append(
                {
                    "section": section["title"], "step": step["label"],
                    "from": step["from"], "to": step["to"], "seeds": len(d),
                    "from_median": level[step["from"]], "to_median": level[step["to"]],
                    "mean": d.mean(), "median": d.median(), "q1": d.quantile(0.25),
                    "q3": d.quantile(0.75), "lower": int((d < 0).sum()),
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def decisions_figure(df: pd.DataFrame, cfg: dict[str, Any], path: Path) -> pd.DataFrame:
    """One row per decision under its section's heading: the paired change in true
    mortality, a dot per seed with the median and middle half of the seeds; on the
    right the two true mortalities and the change. With a `baseline` in the config,
    the top row is that policy, the reference at 0: each seed's true mortality minus
    the policy's median, which shows how far seeds differ before any change. Returns
    `decisions_table`."""
    plt = event_figures._pyplot()

    spec, truth = cfg["decisions"], cfg["truth"]
    table = decisions_table(df, cfg)
    # (name, its table row; None for a heading; "baseline" for the reference row)
    rows: list[tuple[str, pd.Series | str | None]] = []
    start = spec.get("baseline")
    level = df.loc[df["policy"] == start["policy"], truth] if start else pd.Series()
    if not level.empty:
        rows.append((start["label"], "baseline"))
    for title, steps in table.groupby("section", sort=False):
        rows.append((str(title), None))
        rows += [(s["step"], s) for _, s in steps.iterrows()]
    fig, ax = plt.subplots(figsize=(9.4, 0.42 * len(rows) + 1.3), layout="constrained")
    rng = np.random.default_rng(0)
    ax.axvline(0, color=base.INK, lw=1, ls="--", zorder=0)
    at = (1.03, 1.27, 1.42)  # the two mortalities, the change, seeds lower
    for i, (_, step) in enumerate(rows):
        if step is None:
            continue
        y = len(rows) - 1 - i
        if isinstance(step, str):  # the baseline: its seeds around its own median
            mid = level.median()
            event_figures._strip(
                ax, level - mid, y, base.COLOURS[0], "D", cfg["min_seeds"], rng
            )
            event_figures._columns(
                ax, y, [f"{mid:.2f}", "reference", ""], at, base.INK, 8
            )
            continue
        d = event_figures.paired(df, step["from"], step["to"], truth)
        event_figures._strip(ax, d, y, base.COLOURS[0], "o", cfg["min_seeds"], rng)
        cells = [
            f"{step['from_median']:.2f} to {step['to_median']:.2f}",
            f"{step['median'] + 0.0:+.2f}".replace("-0.00", "0.00").replace(
                "+0.00", "0.00"
            ),
            f"{step['lower']}/{step['seeds']}",
        ]
        event_figures._columns(ax, y, cells, at, base.INK, 8)
    heads = ["true mortality", "change", "seeds\nlower"]
    event_figures._columns(ax, len(rows) - 0.45, heads, at, base.MUTED, 7, va="bottom")
    ax.set_yticks(range(len(rows) - 1, -1, -1), [name for name, _ in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(
        "change in true mortality (right of 0: more deaths)",
        fontsize=8, color=base.MUTED,
    )  # fmt: skip
    ax.grid(axis="x", color=base.SHADE, lw=0.8, zorder=0)
    event_figures._rows_axis(ax, headings=[step is None for _, step in rows])
    base._footnote(fig, spec.get("note"))
    base._title(fig, spec["question"], event_figures._seeds(df, spec.get("subtitle")))
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return table


def _without_notes(cfg: Any) -> Any:
    """`cfg` with every figure's `note` left out, so no text is drawn under it."""
    if isinstance(cfg, dict):
        return {k: _without_notes(v) for k, v in cfg.items() if k != "note"}
    return [_without_notes(v) for v in cfg] if isinstance(cfg, list) else cfg


def make_poster(cfg: dict[str, Any], out: Path) -> dict[str, pd.DataFrame]:
    """The three poster figures and a table each into `out`. A figure whose runs do
    not exist yet is skipped with a line saying so. With `notes: false` in the config
    the figures' notes are not drawn under them."""
    out.mkdir(parents=True, exist_ok=True)
    if not cfg.get("notes", True):
        cfg = _without_notes(cfg)
    tables = dict(event_figures.make_event(cfg, out, "cast") or {})  # figures 1 and 3
    df = load_decisions(cfg)
    spec = cfg["decisions"]
    if df is None:
        print(f"decisions skipped: no run folder matches {spec['runs']}")
    else:
        table = decisions_figure(df, cfg, out / f"{spec['name']}.png")
        tables[spec["name"]] = table
        event_figures._save({spec["name"]: table}, out)
    return dict(sorted(tables.items()))
