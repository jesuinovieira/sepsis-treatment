"""Q2 check: on the event clock, are our estimated clinician probabilities the exact ones?

The simulator records the exact probability the clinician gave each action it took
(`Log.act_prob`). On the event-clock table (`sepsis.sim.events`) a row is one decision,
so the cross-fitted classifier of the estimators (`ope.behaviour_prob`) can be compared
with it row by row, which no window table allows. Per seed, on the held-out logs, with
the window tables' seven features, with the event clock's eleven, and with the eleven
plus each clinician's hidden habits (its pressure target, bolus limit and promptness,
and whether the reading is below its target), which no chart holds:

A. the log loss of each (lower is better; the exact one is the floor a classifier
   cannot beat, since it knows each clinician's hidden habits);
B. calibration: rows grouped by their exact probability, the mean estimate in each;
C. what importance sampling sees: per stay, the log of the product of estimate / exact
   over its decisions. 0 for every stay if the estimate were exact; its spread across
   stays is the distortion of the weights that comes from estimating.
D. how much of that the hidden habits explain: what is left with them is estimation
   error; what they remove, no classifier on the chart can recover.

`--floor` sets the least probability a row is scored with (`ope.MIN_PROB` by default,
as the estimators; a small one shows the classifier without it).

Run: uv run python scripts/sim/q2_checks/event_probs.py [--seeds 0 1 2] [--floor 1e-4]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from sepsis import paths
from sepsis.evaluation import harness, ope
from sepsis.sim import binning, events, sim

OUT = paths.OUTPUTS_ROOT / "sim" / "q2_checks"
BINS = [0.0, 0.1, 0.3, 0.6, 0.9, 1.0 + 1e-9]
F = {name: k for k, name in enumerate(events.FEATURES)}


def habits(seed: int, cfg: dict, t: dict[str, np.ndarray]) -> np.ndarray:
    """Per row, the habits of that patient's clinician: pressure target, bolus limit,
    promptness, and whether this reading is below the target. They are drawn once per
    patient and never charted; redrawn here from the random stream that drove the
    clinician when the harness wrote the held-out logs."""
    _, stream = np.random.SeedSequence(harness.STREAMS["ope_logs"] + seed).spawn(2)
    clinician = sim.Clinician(eps=cfg["clinician_eps"])
    clinician.reset(int(t["patient"].max()) + 1, np.random.default_rng(stream))
    target = clinician.target[t["patient"]]
    below = t["S"][:, F["map_last"]] < target
    # The redraw is the right one: above its target, with no vasopressor to wean, the
    # clinician does nothing unless it acts at random, and half its random actions
    # (nothing, a step down from zero) are nothing too
    calm = ~below & (t["S"][:, F["vaso_rate"]] == 0) & (t["A"] == 1)  # no bolus, hold
    assert t["act_prob"][calm].min() >= 1.0 - cfg["clinician_eps"] / 2 - 1e-6
    limit, prompt = clinician.bolus_limit[t["patient"]], clinician.prompt[t["patient"]]
    return np.column_stack([target, limit, prompt, below])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--config", default="ope", help="its data settings name the logs")
    p.add_argument("--floor", type=float, default=ope.MIN_PROB)
    args = p.parse_args()
    cfg = harness.load_config(args.config)["data"]

    summary, calib = [], []
    for seed in args.seeds:
        log = harness.load_data(seed, cfg).ope_logs
        coder = events.EventCoder.fit(log)
        t = events.transitions(log, coder)
        exact, rows = t["act_prob"], np.arange(t["A"].size)
        per_stay = np.bincount(t["patient"])
        sets = {
            "window features (7)": t["S"][:, : len(binning.FEATURES)],
            "event features (11)": t["S"],
            "event features + hidden habits": np.column_stack(
                [t["S"], habits(seed, cfg, t)]
            ),
        }
        for name, X in sets.items():
            P = ope.behaviour_prob(
                X, t["A"], t["patient"], coder.n_actions, seed, floor=args.floor
            )
            est = P[rows, t["A"]]
            ratio = np.zeros(log.n)
            np.add.at(ratio, t["patient"], np.log(est) - np.log(exact))
            summary.append(
                {
                    "seed": seed, "features": name, "floor": args.floor, "rows": est.size,
                    "decisions_per_stay": float(np.median(per_stay)),
                    "logloss_exact": float(-np.log(exact).mean()),
                    "logloss_estimated": float(-np.log(est).mean()),
                    "abs_diff": float(np.abs(est - exact).mean()),
                    "stay_log_ratio_mean": float(ratio.mean()),
                    "stay_log_ratio_sd": float(ratio.std()),
                }
            )  # fmt: skip
            which = np.digitize(exact, BINS) - 1
            for b in range(len(BINS) - 1):
                m = which == b
                calib.append(
                    {
                        "seed": seed, "features": name,
                        "exact_from": BINS[b], "exact_to": min(BINS[b + 1], 1.0),
                        "share_of_rows": float(m.mean()),
                        "exact": float(exact[m].mean()) if m.any() else np.nan,
                        "estimated": float(est[m].mean()) if m.any() else np.nan,
                    }
                )  # fmt: skip
        print(f"seed {seed} done", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    s, c = pd.DataFrame(summary), pd.DataFrame(calib)
    s.to_csv(OUT / "event_probs.csv", index=False, float_format="%.4f")
    c.to_csv(OUT / "event_probs_calibration.csv", index=False, float_format="%.4f")
    fmt = {"float_format": lambda x: f"{x:.3f}"}
    print("\nA, C, D. mean over seeds")
    print(
        s.drop(columns="seed").groupby("features", sort=False).mean().T.to_string(**fmt)
    )
    print("\nB. calibration, mean over seeds")
    by = ["features", "exact_from", "exact_to"]
    print(c.drop(columns="seed").groupby(by, sort=False).mean().to_string(**fmt))
    print(f"\n-> {OUT / 'event_probs.csv'}")


if __name__ == "__main__":
    main()
