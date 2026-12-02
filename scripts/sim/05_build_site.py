"""Build the data and the static figures of the project page (docs/index.html).

    uv run python scripts/sim/05_build_site.py --config configs/sim/site.yaml

Reads harness run folders, the charts of one seed (`01_run.py --save-charts`) and a few
small aggregate files, all named in the config. Writes `<out>/data.js` (every number
the page quotes or plots, plus a few simulated patients for its interactive figures)
and `<out>/figures/*.png`. Simulated patients and aggregates only.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from sepsis import paths

TICK = 1.0 / 12.0  # hours; sepsis.sim.model.TICK (not imported: it pulls in JAX)
MAP_TARGET = 65.0  # mmHg; sepsis.sim.model.MAP_TARGET
WINDOWS = ("1h", "2h", "4h")
# 04_measures.py columns the page quotes: no vasopressor when the pressure is low and none
# runs (share of such held-out states), hours below target, hour of the first vasopressor
BEHAVIOUR = ("probe_no_vaso", "hypo_hours", "vaso_start_h")

# the poster's colours: blue for the simulator, greys for MIMIC-IV
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#ffffff"
BLUE, PALE = "#2a78d6", "#c9c8c2"


def stats(values: list[float]) -> dict[str, float]:
    """Mean and 95% half-width over seeds."""
    v = np.asarray(values, float)
    half = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return {"mean": round(float(v.mean()), 4), "ci": round(float(half), 4), "n": len(v)}


Rows = dict[str, dict[int, dict]]  # policy -> seed -> the merged results.jsonl row


def load_rows(folders: list[str]) -> Rows:
    """Result rows by policy and seed, over run folders (`results.jsonl` in the folder
    or in its `seed*/` subfolders). Columns are merged; later folders win."""
    out: Rows = {}
    for folder in folders:
        root = paths.REPO_ROOT / folder
        for path in [*root.glob("results.jsonl"), *root.glob("seed*/results.jsonl")]:
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                row = out.setdefault(r["policy"], {}).setdefault(int(r["seed"]), {})
                row.update({k: v for k, v in r.items() if v == v})  # NaN: not computed
    return out


def column(seeds: dict[int, dict], names: list[str]) -> list[float]:
    """One value per seed: the first of `names` that the seed's row has."""
    out = []
    for r in seeds.values():
        hit = next((r[n] for n in names if r.get(n) is not None), None)
        if hit is not None:
            out.append(float(hit))
    return out


def summary(seeds: dict[int, dict], cfg: dict) -> dict:
    """What the page shows of one policy: truth, time below target, estimates, patient types."""
    est = cfg["estimates"]
    wis, fqe, ess = (column(seeds, est[k]) for k in ("wis", "fqe", "ess"))
    return {
        "truth": stats(column(seeds, ["mortality"])),
        "hypo": round(float(np.mean(column(seeds, ["hypo_hours"]))), 2),
        "wis": stats(wis) if wis else None,
        "fqe": stats(fqe) if fqe else None,
        "ess": round(float(np.mean(ess)), 1) if ess else None,
        "groups": {
            g: round(float(np.mean(column(seeds, [f"mortality_{g}"]))), 4)
            for g, _ in cfg["groups"]
        },
    }


def last_run(cfg: dict) -> dict:
    """Every number of the page's two result sections, from the last run's folders."""
    rows = load_rows(cfg["runs"])
    names = {key: name for key, (name, _) in cfg["policies"].items()}
    pol = {
        key: summary(rows[name], cfg) | {"label": label}
        for key, (name, label) in cfg["policies"].items()
    }
    pairs = []
    for label, a, b in cfg["pairs"]:
        ra, rb = rows[names[a]], rows[names[b]]
        d = [ra[s]["mortality"] - rb[s]["mortality"] for s in sorted(set(ra) & set(rb))]
        pairs.append({"label": label} | stats(d))
    eps = {}
    for share, folder in cfg["randomness"].items():
        r = load_rows([folder])
        eps[share] = {"clin": summary(r[names["clin"]], cfg)}
        for h in (1, 2, 4):
            for align in ("same", "before"):
                name = cfg["window_policy"].format(hours=h, align=align)
                eps[share][f"{h}{align}"] = summary(r[name], cfg)
    return {
        "seeds": pol["clin"]["truth"]["n"],
        "pol": pol,
        "ladder": [{"key": k, "removed": lost} for k, lost in cfg["ladder"]],
        "early": cfg["early"],
        "others": cfg["others"],
        "pairs": pairs,
        "eps": eps,
        "groups": [{"key": k, "label": lab} for k, lab in cfg["groups"]],
    }


def chart(folder: Path, policy: str) -> dict[str, np.ndarray]:
    """One policy's saved charts: the file name is the policy's label, slugged."""
    slug = re.sub(r"[^a-z0-9]", "-", policy.lower()).rstrip("-")
    (path,) = folder.glob(f"seed*-{slug}.npz")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def first_vaso_hour(vaso: np.ndarray) -> np.ndarray:
    """Hour of the first vasopressor per patient, inf if never."""
    on = vaso > 0
    return np.where(on.any(1), on.argmax(1) * TICK, np.inf)


def behaviour(path: Path) -> dict[str, dict[str, float]]:
    """Seed means of what each policy does (the columns of 04_measures.py)."""
    sums: dict[str, dict[str, list[float]]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            for col in BEHAVIOUR:
                if row[col] not in ("", "nan"):
                    sums.setdefault(row["policy"], {}).setdefault(col, []).append(
                        float(row[col])
                    )
    return {
        p: {c: round(float(np.mean(v)), 3) for c, v in cols.items()}
        for p, cols in sums.items()
    }


def bins_patient(log: dict[str, np.ndarray], hours: int) -> dict:
    """One clinician chart for Figure 1: a patient with several dose changes early on."""
    n = int(hours / TICK)
    vaso, fluid = log["vaso_rate"][:, :n], log["fluid_rate"][:, :n]
    changes = (np.abs(np.diff(vaso, axis=1)) > 1e-6).sum(1)
    start = first_vaso_hour(vaso)
    ok = (start >= 1) & (start <= 6) & (changes >= 6)
    # ... and with a 4 h window that shows the two states apart: the vasopressor is raised
    # in it, the previous window's mean pressure is under 60 and its own is back above 65
    w = int(4 / TICK)
    apart = np.zeros(len(vaso), bool)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # windows without a reading
        for s in range(w, n, w):
            before = np.nanmean(log["map_obs"][:, s - w + 1 : s + 1], axis=1)
            own = np.nanmean(log["map_obs"][:, s + 1 : s + w + 1], axis=1)
            raised = vaso[:, s + w - 1] > vaso[:, s - 1] + 1e-6
            apart |= raised & (before < MAP_TARGET - 5) & (own >= MAP_TARGET)
    i = int(np.flatnonzero(ok & apart)[0])  # the first that qualifies: no hand picking
    obs = log["map_obs"][i, : n + 1]
    ticks = np.flatnonzero(~np.isnan(obs))
    bolus = np.flatnonzero((fluid[i] > 0) & (np.r_[0.0, fluid[i, :-1]] <= 0))
    return {
        "hours": hours,
        "tick": TICK,
        "readings": [[int(t), round(float(obs[t]), 1)] for t in ticks],
        "vaso": [round(float(x), 3) for x in vaso[i]],
        "bolus": [int(t) for t in bolus],
        "apart_share": round(float(apart.mean()), 3),  # patients with such a window
    }


def alignment(cfg: dict) -> dict:
    """The simulator's alignment statistics next to MIMIC-IV's, same fields."""
    sim = json.loads((paths.REPO_ROOT / cfg["sim"]).read_text())
    mimic = json.loads((paths.REPO_ROOT / cfg["mimic"]).read_text())
    out = {"sim": {"label": "Simulator, clinician's logs", "stays": sim["stays"]}}
    for w in WINDOWS:
        d = sim[w]
        low_start, low_end = (
            d["low_no_vaso_read_at_start"],
            d["low_no_vaso_read_at_end"],
        )
        out["sim"][w] = {
            "treated": d["treated"]["share"],
            "two_or_more_changes": d["two_or_more_changes"]["share"],
            "leak_any": d["leak_any_reading_after_change"]["share"],
            "leak_share_p50": d["leak_share_of_readings_after_change"]["p50"],
            "low_start_n": low_start["windows"],
            "low_start_response": low_start["start_rise_or_bolus_in_window"]["share"],
            "low_end_n": low_end["windows"],
            "low_end_response": low_end["start_rise_or_bolus_in_window"]["share"],
            "dose_equals_state": d["dose_level_equals_state_at_start"]["share"],
        }
    return out | mimic["cohorts"]


# ---------- static figures ----------


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10.5,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.grid": True,
            "axes.grid.axis": "x",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
        }
    )


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / "figures" / name, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def fig_grounding(g: dict, out: Path) -> None:
    """The simulator's logs next to MIMIC-IV septic shock: share per bin, same bins."""
    rows = [("sim", "Simulator", BLUE), ("mimic", "MIMIC-IV", INK2)]
    fig, axes = plt.subplots(2, len(g["panels"]), figsize=(8.6, 3.3))
    for c, p in enumerate(g["panels"]):
        e = np.asarray(p["edges"], float)
        top = max(v or 0 for k, _, _ in rows for v in p[k]["share"])
        for r, (k, name, color) in enumerate(rows):
            ax = axes[r, c]
            share = [v or 0 for v in p[k]["share"]]
            ax.bar(
                e[:-1],
                share,
                width=np.diff(e) * 0.86,
                align="edge",
                color=color,
                linewidth=0,
            )
            med = p[k]["median"]
            ax.axvline(min(med, e[-1]), color=INK, lw=1, ls=(0, (3, 2)))
            ax.text(
                0.98,
                0.86,
                f"median {med:.3g}",
                transform=ax.transAxes,
                ha="right",
                fontsize=8.5,
                color=INK2,
            )
            ax.set_xlim(e[0], e[-1])
            ax.set_ylim(0, top * 1.12)
            ax.set_yticks([])
            ax.grid(visible=False)
            ax.spines["bottom"].set_color(MUTED)
            ax.tick_params(axis="x", labelsize=8.5, colors=INK2)
            if r == 0:
                ax.set_title(
                    p["title"].replace(" (", "\n("),
                    loc="left",
                    fontsize=9.5,
                    color=INK,
                    fontweight="bold",
                )
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel(name, color=color, fontsize=10.5, fontweight="bold")
    fig.tight_layout(w_pad=1.2, h_pad=0.6)
    save(fig, out, "grounding.png")


def fig_alignment(al: dict, out: Path) -> None:
    """The same two counts on the simulator's logs and on MIMIC-IV, per window size."""
    panels = [("leak_any", "Alignment\nSame-window state read after the treatment"),
              ("two_or_more_changes", "Bin size\nWindow merges two or more changes")]  # fmt: skip
    series = [("sim", BLUE), ("shock", INK), ("vaso", MUTED), ("all", PALE)]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    for ax, (field, title) in zip(axes, panels, strict=True):
        for j, (key, color) in enumerate(series):
            vals = [al[key][w][field] * 100 for w in WINDOWS]
            x = np.arange(len(WINDOWS)) + (j - 1.5) * 0.21
            ax.bar(
                x,
                vals,
                0.19,
                color=color,
                label=f"{al[key]['label']} ({al[key]['stays']:,} stays)",
            )
            for xi, v in zip(x, vals, strict=True):
                ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", color=INK2, fontsize=7.5)
        ax.set_xticks(
            range(len(WINDOWS)), [w.replace("h", " h windows") for w in WINDOWS]
        )
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold")
        ax.set_ylim(0, 108)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", visible=True)
        ax.tick_params(axis="x", colors=INK)
    axes[0].set_ylabel("% of windows with a treatment change")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2, frameon=False,
                   fontsize=9.5, labelcolor=INK2, handlelength=1, columnspacing=1.4)  # fmt: skip
    save(fig, out, "alignment_mimic.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/sim/site.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((paths.REPO_ROOT / args.config).read_text(encoding="utf-8"))
    out = paths.REPO_ROOT / cfg["out"]
    (out / "figures").mkdir(parents=True, exist_ok=True)

    def read(key: str) -> dict:
        return json.loads((paths.REPO_ROOT / cfg[key]).read_text(encoding="utf-8"))

    last = last_run(cfg["last"])
    reference = load_rows(cfg["reference_runs"])
    charts = paths.REPO_ROOT / cfg["charts"]
    al = alignment(cfg["alignment"])
    reward = read("reward")
    # outcome-only reward minus the damage reward, per window size
    reward["diff"] = {
        w: round(r["outcome"] - r["damage"], 3) for w, r in reward["rows"].items()
    }
    data = {
        "made": datetime.date.today().isoformat(),
        "last": last,
        "no_treatment": stats(column(reference[cfg["no_treatment"]], ["mortality"])),
        "bins": bins_patient(
            chart(charts, cfg["bins_figure"]["policy"]), cfg["bins_figure"]["hours"]
        ),
        "loop": json.loads(
            (paths.REPO_ROOT / cfg["closed_loop"]["out"]).read_text(encoding="utf-8")
        ),
        "behaviour": behaviour(paths.REPO_ROOT / cfg["measures"]),
        "reward": reward,
        "alignment": al,
        "map_target": MAP_TARGET,
    }
    (out / "data.js").write_text(
        "// Generated by scripts/sim/05_build_site.py. Do not edit.\n"
        f"window.SITE = {json.dumps(data, separators=(',', ':'))};\n",
        encoding="utf-8",
    )

    style()
    fig_grounding(read("grounding"), out)
    fig_alignment(al, out)
    print(f"wrote {out / 'data.js'} and 2 figures; {last['seeds']} seeds")
    print(f"{'policy':56s} truth   WIS   FQE  h<65")
    for p in last["pol"].values():
        est = [f"{p[k]['mean']:5.3f}" if p[k] else "    -" for k in ("wis", "fqe")]
        truth = p["truth"]["mean"]
        print(f"{p['label']:56s} {truth:5.3f} {' '.join(est)} {p['hypo']:5.1f}")


if __name__ == "__main__":
    main()
