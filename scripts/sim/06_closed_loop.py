"""Closed-loop traces for the project page: the same patients, a disturbance changed.

    uv run python scripts/sim/06_closed_loop.py --config configs/sim/site.yaml

Takes a few test patients of one seed, sets the hour their antibiotics take effect
(the disturbance) to each value in the config, and runs the simulator on them under
each policy. Writes one JSON file with, per patient, hour and policy: the chart, the
doses, the hidden state and the outcome. Simulated patients only.

The reading noise is the same in every run of a patient, so two traces differ only by
the policy and the disturbance.

`--only KEY ...` runs just those policies and merges their traces into the existing
file (same patients checked), so a slow planner can be added without redoing the rest.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
import yaml

try:
    import resource  # noqa: F401
except ImportError:  # Windows: the harness imports it for compute accounting only
    sys.modules["resource"] = types.ModuleType("resource")

import sepsis.policies.mpc  # noqa: E402, F401  (registers the planners)
from sepsis import paths  # noqa: E402
from sepsis.evaluation import harness  # noqa: E402
from sepsis.sim import model, sim  # noqa: E402

hidden_states = jax.jit(jax.vmap(model.rollout, in_axes=(0, 0, 0)))


def take(patients: model.Patients, idx: np.ndarray) -> model.Patients:
    """The patients at `idx`, as a new batch."""
    theta = {k: v[idx].copy() for k, v in patients["theta"].items()}
    return {"theta": theta, "x0": patients["x0"][idx].copy()}


def trace(log: sim.Log, patients: model.Patients, i: int, step: int) -> dict:
    """One patient's run, one point every `step` ticks."""
    rates = np.stack([log.fluid_rate[i], log.vaso_rate[i]], axis=1)
    theta = {k: jnp.asarray(v[i : i + 1]) for k, v in patients["theta"].items()}
    x = np.asarray(
        hidden_states(jnp.asarray(patients["x0"][i : i + 1]), rates[None], theta)
    )[0]
    x = np.vstack([patients["x0"][i], x])  # (ticks + 1, 6): V, E, c, s, L, D
    read = np.flatnonzero(~np.isnan(log.map_obs[i]))
    given = np.r_[0.0, np.cumsum(log.fluid_rate[i]) * model.TICK]  # litres so far

    def col(a: np.ndarray, digits: int) -> list[float]:
        return [round(float(v), digits) for v in a[::step]]

    return {
        "map": col(log.map_true[i], 1),
        "readings": [[int(t), round(float(log.map_obs[i, t]), 1)] for t in read],
        "vaso": col(log.vaso_rate[i], 3),
        "fluid": col(given, 2),
        "edema": col(x[:, 1], 2),
        "severity": col(x[:, 3], 3),
        "damage": col(x[:, 5], 3),
        "risk": round(float(model.mortality(log.final_damage[i])), 3),
        "low_hours": round(
            float((log.map_true[i, :-1] < model.MAP_TARGET).sum() * model.TICK), 1
        ),
        "fluid_l": round(float(given[-1]), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/sim/site.yaml")
    ap.add_argument("--only", nargs="*", default=[], help="policy keys to (re)run")
    args = ap.parse_args()
    cfg = yaml.safe_load((paths.REPO_ROOT / args.config).read_text(encoding="utf-8"))
    cfg = cfg["closed_loop"]
    for name in cfg.get("plugins", []):  # planners that register on import
        importlib.import_module(name)
    seed, step = cfg["seed"], cfg["every_ticks"]
    data = harness.load_data(seed, cfg["data"])
    score_seed = harness.STREAMS["score"] + seed

    # Patients by a rule, not by hand: quantiles of the clinician's outcome
    clinician = harness.POLICIES["clinician"](data, seed)
    base = sim.simulate(data.test, clinician, seed=score_seed, **data.horizon)
    order = np.argsort(base.final_damage)
    picks = np.array([order[int(q * (len(order) - 1))] for q, _ in cfg["patients"]])
    chosen = take(data.test, picks)

    learned = {}  # trained once: the training logs do not depend on the test patients
    out = {
        "hours": cfg["data"]["episode_hours"],
        "step": step * model.TICK,
        "tick": model.TICK,
        "antibiotics_h": cfg["antibiotics_h"],
        "own_antibiotics_h": [round(float(v), 1) for v in chosen["theta"]["t_abx"]],
        "patients": [label for _, label in cfg["patients"]],
        "policies": [{"key": p["key"], "label": p["label"]} for p in cfg["policies"]],
        "runs": {},  # runs[patient][hour][policy key]
    }
    runs = [[{} for _ in cfg["antibiotics_h"]] for _ in picks]
    path = paths.REPO_ROOT / cfg["out"]
    todo = [p for p in cfg["policies"] if not args.only or p["key"] in args.only]
    if args.only:
        old = json.loads(path.read_text(encoding="utf-8"))
        same = ("antibiotics_h", "own_antibiotics_h", "patients", "step")
        assert all(old[k] == out[k] for k in same), "not the same patients or hours"
        runs = old["runs"]
    for h, hour in enumerate(cfg["antibiotics_h"]):
        patients = take(chosen, np.arange(len(picks)))
        patients["theta"]["t_abx"][:] = hour
        there = dataclasses.replace(data, test=patients)
        for entry in todo:
            key, kind = entry["key"], entry["policy"]
            params = {
                k: v for k, v in entry.items() if k not in ("key", "label", "policy")
            }
            if kind in harness.CACHED_POLICIES:
                if key not in learned:
                    learned[key] = harness.POLICIES[kind](data, seed, **params)
                controller = learned[key]
            else:
                controller = harness.POLICIES[kind](there, seed, **params)
            log = sim.simulate(patients, controller, seed=score_seed, **data.horizon)
            for i in range(len(picks)):
                runs[i][h][key] = trace(log, patients, i, step)
            risks = " ".join(
                f"{runs[i][h][key]['risk']:.2f}" for i in range(len(picks))
            )
            print(f"antibiotics at {hour:4.1f} h  {entry['label']:32s} risk {risks}")
    out["runs"] = runs
    path.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
