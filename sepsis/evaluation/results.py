"""Every harness run in one table, with summaries and the standard figures.

    from sepsis.evaluation import results
    df = results.load()                      # all runs under outputs/sim/runs/
    results.summary(df)                      # mean mortality per policy, ± 1.96 se
    results.paired(df, "clinician (as logged)")  # per-seed differences, same patients

A row is one policy on one seed; columns are whatever the run wrote (settings,
outcomes, estimates), so new columns from a teammate's policy just appear.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from sepsis.evaluation.harness import RUNS_DIR


def load(
    runs: str | Path | Iterable[Path] | None = None, latest: bool = True
) -> pd.DataFrame:
    """Rows of the given run folders (default: all runs), with run metadata columns.

    With `latest`, a policy run twice on the same seed, data and simulator keeps only
    its latest row, so reruns do not count as extra seeds.
    """
    if runs is None:
        folders = sorted(RUNS_DIR.glob("*/results.jsonl"))
    elif isinstance(runs, (str, Path)):
        folders = sorted(Path(runs).glob("results.jsonl")) or sorted(
            RUNS_DIR.glob(f"{runs}/results.jsonl")
        )
    else:
        folders = [Path(r) / "results.jsonl" for r in runs]
    frames = []
    for f in folders:
        manifest = json.loads((f.parent / "manifest.json").read_text())
        rows = [json.loads(line) for line in f.read_text().splitlines() if line]
        frame = pd.DataFrame(rows)
        frame["version"], frame["sim_hash"] = manifest["version"], manifest["sim_hash"]
        frame["data_key"] = Path(manifest["data_cache"]).name
        frame["started"] = manifest["started"]
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"no results.jsonl under {runs or RUNS_DIR}")
    df = pd.concat(frames, ignore_index=True)
    if latest:
        df = df.sort_values("started", kind="stable")
        df = df.drop_duplicates(["policy", "seed", "data_key", "sim_hash"], keep="last")
    return df.reset_index(drop=True)


def summary(
    df: pd.DataFrame, metric: str = "mortality", by: str | list[str] = "policy"
) -> pd.DataFrame:
    """Mean of `metric` across seeds per group, with a 95% interval half-width."""
    g = df.groupby(by, sort=False)[metric]
    out = pd.DataFrame(
        {
            "mean": g.mean(),
            "ci95": 1.96 * g.std(ddof=1) / np.sqrt(g.count()),
            "seeds": g.count(),
        }
    )
    return out.sort_values("mean")


def paired(df: pd.DataFrame, reference: str, metric: str = "mortality") -> pd.DataFrame:
    """Each policy minus `reference`, seed by seed (same patients and noise), averaged."""
    wide = df.pivot_table(index="seed", columns="policy", values=metric)
    diff = wide.sub(wide[reference], axis=0).drop(columns=reference)
    n = diff.count()
    out = pd.DataFrame(
        {
            "mean_diff": diff.mean(),
            "ci95": 1.96 * diff.std(ddof=1) / np.sqrt(n),
            "seeds": n,
        }
    )
    return out.sort_values("mean_diff")


def plot_policies(df: pd.DataFrame, path: Path, metric: str = "mortality") -> None:
    """Dot and 95% interval per policy, sorted; one dot per seed behind it."""
    import matplotlib.pyplot as plt

    s = summary(df, metric)
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(s) + 1.2))
    for i, (name, r) in enumerate(s.iterrows()):
        seeds = df.loc[df["policy"] == name, metric]
        ax.scatter(seeds, np.full(len(seeds), i), s=10, color="#b8b6ae", zorder=1)
        ax.errorbar(
            r["mean"],
            i,
            xerr=r["ci95"],
            fmt="o",
            color="#2f5f8a",
            ms=6,
            lw=2,
            capsize=0,
            zorder=2,
        )
    ax.set_yticks(range(len(s)), s.index)
    ax.set_xlabel(f"{metric} (mean across seeds, 95% interval)")
    ax.grid(axis="x", color="#e4e3dc")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_estimates(
    df: pd.DataFrame, estimate: str, path: Path, truth: str = "mortality"
) -> None:
    """An off-policy estimate against the true value, one dot per policy and seed."""
    import matplotlib.pyplot as plt

    d = df.dropna(subset=[estimate])
    fig, ax = plt.subplots(figsize=(5.5, 5))
    lo, hi = d[[truth, estimate]].min().min(), d[[truth, estimate]].max().max()
    ax.plot(
        [lo, hi], [lo, hi], color="#8a8882", lw=1, ls="--", label="estimate = truth"
    )
    for name, g in d.groupby("policy", sort=False):
        ax.scatter(g[truth], g[estimate], s=14, label=name)
    ax.set_xlabel(f"true {truth}")
    ax.set_ylabel(estimate)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
