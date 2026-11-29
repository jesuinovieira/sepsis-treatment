"""Q2 check: on the event clock, are our estimated clinician probabilities the exact ones?

The simulator records the exact probability the clinician gave each action it took
(`Log.act_prob`). On the event-clock table (`sepsis.sim.events`) a row is one decision,
so the cross-fitted classifier of the estimators (`ope.behaviour_prob`) can be compared
with it row by row, which no window table allows. Per seed, on the held-out logs, with
the window tables' seven features and with the event clock's eleven:

A. the log loss of each (lower is better; the exact one is the floor a classifier
   cannot beat, since it knows each clinician's hidden habits);
B. calibration: rows grouped by their exact probability, the mean estimate in each;
C. what importance sampling sees: per stay, the log of the product of estimate / exact
   over its decisions. 0 for every stay if the estimate were exact; its spread across
   stays is the distortion of the weights that comes from estimating.

Run: uv run python scripts/sim/q2_checks/event_probs.py [--seeds 0 1 2]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from sepsis import paths
from sepsis.evaluation import harness, ope
from sepsis.sim import binning, events

OUT = paths.OUTPUTS_ROOT / "sim" / "q2_checks"
BINS = [0.0, 0.1, 0.3, 0.6, 0.9, 1.0 + 1e-9]
SETS = {"window features (7)": len(binning.FEATURES), "event features (11)": None}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--config", default="ope", help="its data settings name the logs")
    args = p.parse_args()
    cfg = harness.load_config(args.config)["data"]

    summary, calib = [], []
    for seed in args.seeds:
        log = harness.load_data(seed, cfg).ope_logs
        coder = events.EventCoder.fit(log)
        t = events.transitions(log, coder)
        exact, rows = t["act_prob"], np.arange(t["A"].size)
        per_stay = np.bincount(t["patient"])
        for name, width in SETS.items():
            P = ope.behaviour_prob(
                t["S"][:, :width], t["A"], t["patient"], coder.n_actions, seed
            )
            est = P[rows, t["A"]]
            ratio = np.zeros(log.n)
            np.add.at(ratio, t["patient"], np.log(est) - np.log(exact))
            summary.append(
                {
                    "seed": seed, "features": name, "rows": est.size,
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
    print("\nA, C. mean over seeds")
    print(
        s.drop(columns="seed").groupby("features", sort=False).mean().T.to_string(**fmt)
    )
    print("\nB. calibration, mean over seeds")
    by = ["features", "exact_from", "exact_to"]
    print(c.drop(columns="seed").groupby(by, sort=False).mean().to_string(**fmt))
    print(f"\n-> {OUT / 'event_probs.csv'}")


if __name__ == "__main__":
    main()
