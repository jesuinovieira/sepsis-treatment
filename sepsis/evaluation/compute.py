"""What each policy costs to build and to run, from the timings the harness records.

Training is the work done once, before any patient: fitting a learner (`train_seconds`)
or TFM (`tfm_train_seconds`, also on rows that reused the model). Deciding is the work
done for the patients: the time spent in `act`, plus the oracle's plan, made for the
whole stay when it is built (`plan_seconds`). Deciding is given per patient-hour of
care, so policies with different clocks and test sets compare. Times are wall-clock
on the row's `device` (a GPU model, or `cpu` with `cpus` cores); the CPU-seconds
columns count every core's time.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Kinds whose build is training; the others build in negligible time, except the
# oracle, whose build is its plan (counted as deciding) and TFM (its own column)
LEARNERS = ("fqi", "cql", "bc", "fqi_change", "fqi_event", "bc_event")


def load(folders: list[Path]) -> pd.DataFrame:
    """Rows of the given run folders (results.jsonl, any seed layout), each with its
    run's test-set size and hours of care."""
    frames = []
    for results in sorted(f for d in folders for f in d.rglob("results.jsonl")):
        cfg = yaml.safe_load((results.parent / "config.yaml").read_text())
        rows = [json.loads(line) for line in results.read_text().splitlines() if line]
        frame = pd.DataFrame(rows)
        frame["n_test"] = cfg["data"]["test"]
        frame["episode_hours"] = cfg["data"]["episode_hours"]
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"no results.jsonl under {folders}")
    return pd.concat(frames, ignore_index=True)


def per_row(df: pd.DataFrame) -> pd.DataFrame:
    """Training and deciding seconds of each row (wall and CPU), deciding per
    patient-hour, and the first `act` call alone (mostly JIT compiling)."""
    col = lambda name: df.get(name, pd.Series(np.nan, index=df.index)).fillna(0.0)  # noqa: E731
    learner = df["kind"].isin(LEARNERS)
    out = pd.DataFrame(index=df.index)
    out["train_s"] = np.where(learner, col("train_seconds"), col("tfm_train_seconds"))
    out["train_cpu_s"] = np.where(learner, col("train_cpu_seconds"), np.nan)
    # the oracle plans the whole stay when built; other planners plan inside `act`
    oracle = df["kind"] == "mpc_oracle"
    out["decide_s"] = col("act_seconds") + np.where(oracle, col("plan_seconds"), 0.0)
    out["decide_cpu_s"] = col("act_cpu_seconds")
    out["first_act_s"] = col("act_first_seconds")
    patient_hours = df["n_test"] * df["episode_hours"]
    out["decide_ms_per_patient_hour"] = 1e3 * out["decide_s"] / patient_hours
    return out


def table(df: pd.DataFrame) -> pd.DataFrame:
    """Median over seeds per policy, with the device and cores it ran on."""
    full = pd.concat([df[["policy", "kind", "seed"]], per_row(df)], axis=1)
    for c in ("device", "cpus", "hours"):
        full[c] = df.get(c)
    mpc = df["kind"].str.startswith("mpc_") | (df["kind"] == "tfm_phi")
    full.loc[mpc & full["hours"].isna(), "hours"] = 1.0  # the MPC policies' default
    keys = ["policy", "kind"]
    agg = full.groupby(keys, dropna=False).agg(
        seeds=("seed", "nunique"),
        hours=("hours", "first"),
        device=("device", lambda s: "/".join(sorted(s.dropna().astype(str).unique()))),
        cpus=("cpus", "median"),
        train_s=("train_s", "median"),
        train_cpu_s=("train_cpu_s", "median"),
        decide_s=("decide_s", "median"),
        decide_ms_per_patient_hour=("decide_ms_per_patient_hour", "median"),
        first_act_s=("first_act_s", "median"),
    )
    return agg.reset_index().sort_values(["kind", "hours"], na_position="first")


def short(r: pd.Series) -> str:
    """A point's label: the policy's kind and clock (full names are in the table)."""
    name = str(r["kind"]).replace("mpc_", "MPC ").replace("_", " ")
    policy = str(r["policy"])
    for tag in ("chart", "full", "levels", "align=same", "40%", "no random"):
        if tag in policy:
            name += f" {tag}"
    h = r["hours"]
    if pd.notna(h):
        name += " 5 min" if h < 1 else f" {h:g} h"
    return name


def plot(tab: pd.DataFrame, path: Path) -> None:
    """Training time against deciding time per patient-hour, log-log; policies with
    no training sit on the left edge."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6.5))
    floor = 0.5 * tab.loc[tab["train_s"] > 0, "train_s"].min()
    kinds = sorted(tab["kind"].unique())
    colors = dict(zip(kinds, plt.get_cmap("tab10").colors, strict=False))
    markers = {1.0: "o", 2.0: "s", 4.0: "^"}
    for _, r in tab.iterrows():
        x = r["train_s"] if r["train_s"] > 0 else floor
        y = max(r["decide_ms_per_patient_hour"], 1e-4)
        ax.scatter(
            x,
            y,
            color=colors[r["kind"]],
            marker=markers.get(r["hours"], "D"),
            edgecolor="black",
            linewidth=0.4,
            s=55,
        )
        ax.annotate(
            short(r),
            (x, y),
            fontsize=6,
            xytext=(4, 3),
            textcoords="offset points",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axvline(floor, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("training, seconds (left of the dotted line: none)")
    ax.set_ylabel("deciding, ms per patient-hour")
    ax.set_title(
        "Compute per policy, median over seeds\n"
        "marker: o 1 h, s 2 h, ^ 4 h, D other clocks",
        fontsize=10,
    )
    handles = [
        plt.Line2D([], [], color=colors[k], marker="o", ls="", label=k) for k in kinds
    ]
    ax.legend(handles=handles, fontsize=7, loc="best")
    devices = ", ".join(sorted(set("/".join(tab["device"].dropna()).split("/"))))
    fig.text(0.01, 0.01, f"devices: {devices}", fontsize=6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
