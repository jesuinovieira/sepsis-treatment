"""Write the data behind the team site's Explorer page: a few patients, one seed.

    uv run python scripts/sim/03_build_explorer.py --sweep outputs/sim/runs/<run> [<run> ...]
    uv run python scripts/sim/03_build_explorer.py --slurm ...      # same, as a CPU job

Eight test patients of one seed, from the mildest to
the sickest course under the clinician, each under the clinician and the policies
below; what the 4/2/1-h tables read from the clinician's chart; and, from `--sweep`
(harness run folders, merged, or one older results.json folder), each policy's outcome
on every seed. Output: outputs/sim/explorer.json (small, synthetic).
"""

from __future__ import annotations

import argparse
import datetime
import json
import shlex
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from sepsis import paths
from sepsis.evaluation import harness, results
from sepsis.sim import binning, model, sim

# Policies shown per patient (key, harness entry); labels come from harness.label.
SHOWN = [
    ("clin", {"policy": "clinician", "name": "clinician (as logged)"}),
    ("none", {"policy": "no_treatment"}),
    ("u4", {"policy": "fqi", "hours": 4, "align": "same"}),
    ("c4", {"policy": "fqi", "hours": 4, "align": "before"}),
    ("u1", {"policy": "fqi", "hours": 1, "align": "same"}),
    ("c1", {"policy": "fqi", "hours": 1, "align": "before"}),
]
N_SHOWN = 8
CHART_HOURS = 48  # first section: the clinician's chart, 5-min ticks
EVERY = 3  # second section: one point every 3 ticks (15 min)
FOLLOW_EVERY = 12  # both sections, the untreated follow-up: one point an hour
WINDOWS = (1, 2, 4)  # bin sizes in hours for the first section
SWEEP_COLS = ("policy", "seed", "mortality", "damage", "fluid_l", "vaso_mean")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="sweep", help="data settings to use")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--sweep", type=Path, nargs="+", help="run folders with results for every seed"
    )
    p.add_argument(
        "--out", type=Path, default=paths.OUTPUTS_ROOT / "sim" / "explorer.json"
    )
    p.add_argument("--slurm", action="store_true", help="submit as a CPU job")
    args = p.parse_args()
    if args.slurm:
        argv = [a for a in sys.argv[1:] if a != "--slurm"]
        cmd = f"cd {shlex.quote(str(paths.REPO_ROOT))} && uv run python scripts/sim/03_build_explorer.py {shlex.join(argv)}"
        out = subprocess.run(
            [
                "sbatch",
                "--partition=long-cpu",
                "--cpus-per-task=8",
                "--mem=16G",
                "--time=1:00:00",
                "--job-name=explorer",
                f"--output={paths.REPO_ROOT / 'tmp' / 'slurm-%j.out'}",
                f"--wrap={cmd}",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        print(out.stdout.strip())
        return

    cfg = harness.load_config(args.config)
    data = harness.load_data(args.seed, cfg["data"])
    logs = {}
    for key, entry in SHOWN:
        params = {k: v for k, v in entry.items() if k not in ("policy", "name")}
        controller = harness.POLICIES[entry["policy"]](data, args.seed, **params)
        logs[key] = sim.simulate(
            data.test,
            controller,
            seed=harness.STREAMS["score"] + args.seed,
            **data.horizon,
        )
        print("simulated", harness.label(entry), flush=True)

    # Patients spread from the mildest to the sickest course under the clinician
    order = np.argsort(logs["clin"].final_damage)
    picks = order[np.linspace(0, len(order) - 1, N_SHOWN).round().astype(int)]
    follow = int(round(data.horizon["follow_up"] / model.TICK))
    truth = {key: replay(data.test, log, follow) for key, log in logs.items()}
    patients = [
        patient(
            logs,
            int(i),
            "ABCDEFGHIJKL"[r],
            {k: (s[i], m[i]) for k, (s, m) in truth.items()},
        )
        for r, i in enumerate(picks)
    ]

    out = {
        "made": datetime.date.today().isoformat(),
        "version": harness.code_version(),
        "sim_hash": harness.sim_hash(),
        "seed": args.seed,
        "tick": model.TICK,
        "every": EVERY,
        "hours": CHART_HOURS,
        "follow_every": FOLLOW_EVERY,
        "policies": [{"key": k, "label": harness.label(e)} for k, e in SHOWN],
        "patients": patients,
        "sweep": sweep(args.sweep) if args.sweep else None,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, separators=(",", ":")))
    print(f"-> {args.out} ({args.out.stat().st_size / 1e3:.0f} kB)")


def replay(
    patients: model.Patients, log: sim.Log, follow: int
) -> tuple[np.ndarray, np.ndarray]:
    """True states (n, T + 1, 6) and pressures (n, T + 1): the decisions under the
    logged rates, then `follow` ticks untreated, as `sim.simulate` runs them.

    The dynamics are deterministic, so this repeats the run: checked against the
    logged damage and the final damage. Gives what the log lacks (lactate, and the
    follow-up)."""
    theta = {k: jnp.asarray(v) for k, v in patients["theta"].items()}
    x = jnp.asarray(patients["x0"])
    zero = jnp.zeros((log.n, 2), jnp.float32)
    states, maps = [np.asarray(x)], [np.asarray(model.batched_map(x, theta))]
    for tick in range(log.ticks + follow):
        if tick < log.ticks:
            u = jnp.stack(
                [
                    jnp.asarray(log.fluid_rate[:, tick]),
                    jnp.asarray(log.vaso_rate[:, tick]),
                ],
                axis=1,
            )
        else:
            u = zero
        x = model.batched_step(x, u, tick * model.TICK, theta)
        states.append(np.asarray(x))
        maps.append(np.asarray(model.batched_map(x, theta)))
    s, m = np.stack(states, 1), np.stack(maps, 1)
    gaps = (
        np.abs(s[:, : log.ticks + 1, 5] - log.damage).max(),
        np.abs(s[:, -1, 5] - log.final_damage).max(),
        np.abs(m[:, : log.ticks + 1] - log.map_true).max(),
    )
    assert max(gaps) < 1e-3, f"replay does not reproduce the run: {gaps}"
    print("replay gaps (damage, final damage, MAP):", gaps, flush=True)
    return s, m


def patient(
    logs: dict[str, sim.Log],
    i: int,
    name: str,
    truth: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict:
    """One patient: the clinician's chart, its windows, and every policy's course.
    `truth[key]` is the patient's true states and pressures under that policy, over
    the decisions and the follow-up, from `replay`."""
    clin = logs["clin"]
    n = int(round(CHART_HOURS / model.TICK))
    assert n == clin.ticks, "the chart covers all the decisions"
    states, _ = truth["clin"]

    def follow_up(key: str) -> dict:  # hourly, from the last decision to the outcome
        s, m = truth[key]
        return {
            "map": series(m[n::FOLLOW_EVERY], 1),
            "lact": series(s[n::FOLLOW_EVERY, 4], 2),
            "damage": series(s[n::FOLLOW_EVERY, 5], 3),
        }

    chart = {
        "obs": series(clin.map_obs[i, : n + 1], 1),
        "true": series(clin.map_true[i, : n + 1], 1),
        "fluid": series(clin.fluid_rate[i, :n], 3),
        "vaso": series(clin.vaso_rate[i, :n], 3),
        "lact_obs": series(clin.lact_obs[i, : n + 1], 2),
        "lact_true": series(states[: n + 1, 4], 2),
        "damage": series(clin.damage[i, : n + 1], 4),
        "follow": follow_up("clin"),
    }
    one = slice_log(clin, i)
    windows = {}
    for hours in WINDOWS:
        w = int(round(hours / model.TICK))
        fl, va = binning.ActionCoder.window_treatment(one, w)
        rows = []
        for k in range(n // w):
            start, end = k * w, (k + 1) * w
            before = binning.features_at(one, start, w)[0]
            same = binning.features_at(one, end, w)[0]
            # usual MAP, fluid so far, vaso; corrected the same; window's fluid and
            # top vaso; usual and corrected lactate
            rows.append(
                [round(float(x), 2) for x in (*same[[0, 4, 5]], *before[[0, 4, 5]])]
                + [round(float(fl[0, k]), 2), round(float(va[0, k]), 3)]
                + [round(float(same[2]), 2), round(float(before[2]), 2)]
            )
        windows[str(hours)] = rows
    runs = {}
    for key, log in logs.items():
        cum = np.concatenate([[0.0], np.cumsum(log.fluid_rate[i]) * model.TICK])
        runs[key] = {
            "map": series(log.map_true[i, ::EVERY], 1),
            "damage": series(log.damage[i, ::EVERY], 3),
            "fluid": series(cum[::EVERY], 2),
            "vaso": series(log.vaso_rate[i, ::EVERY], 3),
            "lact": series(truth[key][0][: n + 1 : EVERY, 4], 2),
            "follow": follow_up(key),
            "final": round(float(log.final_damage[i]), 3),
        }
    return {"name": name, "chart": chart, "windows": windows, "runs": runs}


def slice_log(log: sim.Log, i: int) -> sim.Log:
    """The chart of patient `i` alone, as a one-patient Log."""
    return sim.Log(
        **{
            f: getattr(log, f)[i : i + 1]
            for f in ("map_obs", "lact_obs", "fluid_rate", "vaso_rate")
            + ("damage", "map_true", "final_damage")
        }
    )


def series(a: np.ndarray, digits: int) -> list[float | None]:
    return [None if np.isnan(v) else round(float(v), digits) for v in a]


def sweep(folders: list[Path]) -> dict:
    """Every policy's outcome on every seed, from harness runs or one older sweep.

    A policy found in several runs on the same seed keeps its latest row."""
    if all((f / "results.jsonl").exists() for f in folders):
        df = results.load(folders)
        rows = df.to_dict("records")
        version = ", ".join(sorted(df["version"].astype(str).unique()))
    else:
        assert len(folders) == 1, "an older results.json folder cannot be merged"
        old = json.loads((folders[0] / "results.json").read_text())
        rows, version = old["rows"], old["version"]
    keep = [{k: r[k] for k in SWEEP_COLS if k in r} for r in rows]
    for r in keep:
        for k in SWEEP_COLS[2:]:
            r[k] = round(float(r[k]), 4)
    # A per-seed or merged subfolder is named after its run, the folder above it
    names = {
        f.parent.name if f.name.startswith(("seed", "merged")) else f.name
        for f in folders
    }
    source = ", ".join(sorted(names))
    return {"source": source, "version": version, "rows": keep}


if __name__ == "__main__":
    main()
