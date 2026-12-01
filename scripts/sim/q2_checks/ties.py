"""Q2 check: figure 8 with near-equal estimates counted as ties.

Each seed, each estimator: the tie set is every candidate whose estimate is within
`delta` of the lowest. A team that cannot tell them apart picks one at random, so the
pick's expected true mortality is the tie set's mean. Also: how big the tie set is,
and how often the truly best policy of the pool is in it.

Run: uv run python scripts/sim/q2_checks/ties.py
"""

from __future__ import annotations

import pandas as pd

from sepsis.evaluation import harness, ope_figures

DELTAS = (0.0, 0.02, 0.05)


def main() -> None:
    cfg = harness.load_config("configs/sim/ope_figures.yaml")
    df = ope_figures.add_derived(ope_figures.load("*-last-ope-eps20-*"), cfg["derived"])
    sel = cfg["selection"]
    clin = df.loc[df["kind"] == "clinician", "mortality"].mean()
    rows = []
    for pool, spec in sel["pools"].items():
        d = ope_figures.learners(ope_figures.select(df, spec, cfg), cfg["classes"])
        for seed, g in d.groupby("seed"):
            best = g.loc[g["mortality"].idxmin(), "policy"]
            for est in sel["estimators"]:
                ok = g.dropna(subset=[est])
                if ok.empty:
                    continue
                low = ok[est].min()
                for delta in DELTAS:
                    tie = ok[ok[est] <= low + delta + 1e-12]
                    rows.append(
                        {"pool": pool, "estimator": est, "delta": delta, "seed": seed,
                         "size": len(tie), "pick_truth": tie["mortality"].mean(),
                         "best_in": best in set(tie["policy"]),
                         "best_truth": g["mortality"].min()}
                    )  # fmt: skip
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    out = r.groupby(["pool", "estimator", "delta"], sort=False).agg(
        size=("size", "median"),
        pick_truth=("pick_truth", "median"),
        best_in=("best_in", "mean"),
        best_truth=("best_truth", "median"),
    )
    print(f"clinician's true mortality: {clin:.3f}")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
