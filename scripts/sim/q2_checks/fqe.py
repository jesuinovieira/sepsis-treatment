"""Q2 check: why FQE is optimistic and misses the timing gap (figures 2, 7).

A. Per policy and seed, on the previous-state table: FQE's error (estimate - truth)
   against how the policy's actions differ from the clinician's (rare actions, less or
   more fluid and vasopressor). If rare actions drove the error, it would grow with them.
B. Confounding by indication: a window's action summarises doses the clinician chose
   while watching readings inside the window, which a previous state does not hold. If
   the action carries information about the patient's hidden course beyond the state,
   predicting the course from (state, action) beats predicting it from the state alone.
   The course: when antibiotics take effect (`t_abx`) and severity at admission, both
   simulator settings no chart has. Cross-validated by patient.

Run: uv run python scripts/sim/q2_checks/fqe.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold

from sepsis import paths  # noqa: E402
from sepsis.evaluation import harness, ope, ope_figures

OUT = paths.OUTPUTS_ROOT / "sim" / "q2_checks"  # the CSVs, next to the runs
OUT.mkdir(parents=True, exist_ok=True)

RUNS = sorted(harness.RUNS_DIR.glob("*-ope-full-*"))
LOW = 0.05  # a clinician probability below this is a rare action


def part_a(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    learned = df[(df["kind"] != "clinician") & (df["sample"] != True)]  # noqa: E712
    for folder in RUNS:
        cfg = yaml.safe_load((folder / "config.yaml").read_text())
        first = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()[0]
        seed = json.loads(first)["seed"]
        data = harness.load_data(seed, cfg["data"])
        cache: dict = {}
        for _, r in learned[learned["seed"] == seed].iterrows():
            t = ope.load_answers(folder, data, r["policy"], "before")
            w = t.coder.window
            if w not in cache:
                cache[w] = ope.behaviour_prob(
                    t.S, t.A, t.patient, t.coder.n_actions, seed
                )
            P_b = cache[w]
            pf, pv = t.coder.decode(t.pi)
            cf, cv = t.coder.decode(t.A)
            rows.append(
                {
                    "policy": r["policy"],
                    "seed": seed,
                    "align": r["align"],
                    "err_trees": r["fqe_corrected"] - r["mortality"],
                    "err_knn": r.get("fqe_knn", np.nan) - r["mortality"]
                    if r["align"] == "before"
                    else np.nan,
                    "rare": float((P_b[np.arange(t.A.size), t.pi] < LOW).mean()),
                    "fluid_diff": float((pf - cf).mean()),
                    "vaso_diff": float((pv - cv).mean()),
                    "truth": r["mortality"],
                    "fqe": r["fqe_corrected"],
                }
            )
    return pd.DataFrame(rows)


def part_b(seeds: int = 5) -> pd.DataFrame:
    rows = []
    for folder in RUNS[:seeds]:
        cfg = yaml.safe_load((folder / "config.yaml").read_text())
        first = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()[0]
        seed = json.loads(first)["seed"]
        data = harness.load_data(seed, cfg["data"])
        hidden = {
            "t_abx": data.ope_patients["theta"]["t_abx"],
            "severity": data.ope_patients["x0"][:, 3],
        }
        for hours in (1, 4):
            for align in ("before", "same"):
                b = ope.bin_logs(data.ope_logs, hours * 12, align)
                fl, va = b.coder.decode(b.A)
                X_s = b.S
                X_sa = np.column_stack([b.S, fl, va])
                for name, h in hidden.items():
                    y = h[b.patient]
                    r2 = {}
                    for label, X in (("state", X_s), ("state+action", X_sa)):
                        pred = np.zeros(y.size)
                        for fit, held in GroupKFold(5).split(X, y, b.patient):
                            reg = ExtraTreesRegressor(
                                n_estimators=100, min_samples_leaf=50, n_jobs=-1,
                                random_state=seed,
                            ).fit(X[fit], y[fit])  # fmt: skip
                            pred[held] = reg.predict(X[held])
                        r2[label] = r2_score(y, pred)
                    rows.append(
                        {
                            "seed": seed,
                            "hours": hours,
                            "states": "previous"
                            if align == "before"
                            else "overlapping",
                            "hidden": name,
                            "r2_state": r2["state"],
                            "r2_state_action": r2["state+action"],
                            "gain": r2["state+action"] - r2["state"],
                        }
                    )
        print(f"B: seed {seed} done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    pd.set_option("display.width", 220)
    cfg = harness.load_config("configs/sim/ope_figures.yaml")
    df = ope_figures.add_derived(ope_figures.load("*-ope-full-*"), cfg["derived"])
    a = part_a(df)
    a.to_csv(OUT / "fqe_a.csv", index=False)
    labels = {n: ope_figures.short_label(g.iloc[0]) for n, g in df.groupby("policy")}
    a["label"] = a["policy"].map(labels)
    print("A. per policy, medians over seeds (previous-state table):")
    cols = ["truth", "fqe", "err_trees", "err_knn", "rare", "fluid_diff", "vaso_diff"]
    print(a.groupby("label")[cols].median().round(3).to_string())
    print("\nA. correlation with FQE trees error, over policies and seeds:")
    print(
        a[["err_trees", "rare", "fluid_diff", "vaso_diff"]].corr()["err_trees"].round(2)
    )
    prev = a[a["align"] == "before"]
    print("\nA. same, previous-state policies only:")
    print(
        prev[["err_trees", "rare", "fluid_diff", "vaso_diff"]]
        .corr()["err_trees"]
        .round(2)
    )
    b = part_b()
    b.to_csv(OUT / "fqe_b.csv", index=False)
    print(
        "\nB. R2 of the hidden course from state vs state+action (median over seeds):"
    )
    print(
        b.groupby(["hidden", "hours", "states"])[
            ["r2_state", "r2_state_action", "gain"]
        ]
        .median()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
