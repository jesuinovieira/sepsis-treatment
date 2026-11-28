"""Q2 check: which held-out stays carry the WIS weight (figures 3, 4, 5).

For each case (policy, scoring table, softening) and seed: the normalised stay weights,
then the weighted mean of each stay attribute against the plain mean over all stays. If
the weight sits on milder or less-treated stays, the weighted severity and treatment
fall below the plain ones. Aggregates over the 20 seeds only.

Run: uv run python scripts/sim/q2_checks/weights.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from sepsis import paths  # noqa: E402
from sepsis.evaluation import harness, ope
from sepsis.sim import model

OUT = paths.OUTPUTS_ROOT / "sim" / "q2_checks"  # the CSVs, next to the runs
OUT.mkdir(parents=True, exist_ok=True)

RUNS = sorted(harness.RUNS_DIR.glob("*-ope-full-*"))
FQI = "FQI 4 h bins, align=before"
CASES = [  # (label, policy, table, soften)
    ("FQI 4h constrained, 0.99", FQI, "before", 0.99),
    ("FQI 4h no constraint, 0.99", FQI + ", no support constraint", "before", 0.99),
    (
        "FQI 4h overlapping, on overlapping, 0.99",
        "FQI 4 h bins, align=same",
        "same",
        0.99,
    ),
    (
        "FQI 4h overlapping, on previous, 0.99",
        "FQI 4 h bins, align=same",
        "before",
        0.99,
    ),
    (
        "FQI 2h overlapping, on overlapping, 0.99",
        "FQI 2 h bins, align=same",
        "same",
        0.99,
    ),
    (
        "FQI 2h overlapping, on previous, 0.99",
        "FQI 2 h bins, align=same",
        "before",
        0.99,
    ),
    *[(f"FQI 4h constrained, {s}", FQI, "before", s) for s in (None, 0.9, 0.7)],
    *[
        (f"CQL 4h, {s}", "CQL 4 h bins, align=before", "before", s)
        for s in (None, 0.99, 0.9, 0.7)
    ],
    *[
        (f"BC 4h, {s}", "BC 4 h bins, align=before", "before", s)
        for s in (None, 0.99, 0.9, 0.7)
    ],
]


def stay_attributes(data: harness.SeedData) -> pd.DataFrame:
    """Per held-out stay: severity at admission, treatment over the 48 h, outcome."""
    p, log = data.ope_patients, data.ope_logs
    return pd.DataFrame(
        {
            "severity": p["x0"][:, 3],  # s0, sepsis severity at admission
            "t_abx": p["theta"]["t_abx"],  # h until antibiotics act
            "fluid_l": log.fluid_rate.sum(axis=1) * model.TICK,
            "vaso_mean": log.vaso_rate.mean(axis=1),
            "mortality": model.mortality(log.final_damage),
        }
    )


def weights(t: ope.Table, P_b: np.ndarray, soften: float | None) -> np.ndarray:
    """Normalised stay weights, as `ope.wis` computes them (zeros where unmatched)."""
    pi_prob = t.prob_of(t.A)
    if soften is not None and t.P is None:
        pi_prob = np.where(
            t.pi == t.A, soften, (1.0 - soften) / (t.coder.n_actions - 1)
        )
    with np.errstate(divide="ignore"):
        log_ratio = np.log(pi_prob) - np.log(P_b[np.arange(t.A.size), t.A])
    log_w = np.zeros(t.n)
    np.add.at(log_w, t.patient, log_ratio)
    if not np.isfinite(log_w).any():
        return np.full(t.n, np.nan)
    w = np.exp(log_w - log_w[np.isfinite(log_w)].max())
    return w / w.sum()


def main() -> None:
    rows = []
    for folder in RUNS:
        cfg = yaml.safe_load((folder / "config.yaml").read_text())
        seed = json.loads(
            (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )["seed"]
        data = harness.load_data(seed, cfg["data"])
        att = stay_attributes(data)
        cache: dict = {}
        for label, policy, table, soften in CASES:
            t = ope.load_answers(folder, data, policy, table)
            key = (t.coder.window, table)
            if key not in cache:
                cache[key] = ope.behaviour_prob(
                    t.S, t.A, t.patient, t.coder.n_actions, seed
                )
            w = weights(t, cache[key], soften)
            if np.isnan(w).all():
                rows.append({"case": label, "seed": seed})
                continue
            top = np.argsort(w)[::-1]
            dis = np.zeros(t.n)
            np.add.at(dis, t.patient, (t.pi != t.A).astype(float))
            row = {
                "case": label,
                "seed": seed,
                "ess": 1 / (w**2).sum(),
                "top1": w[top[0]],
                "top3": w[top[:3]].sum(),
                "top1_disagree": dis[top[0]],
                "median_disagree": np.median(dis),
                "windows": t.A.size // t.n,
            }
            for c in att:
                row[f"w_{c}"] = float((w * att[c]).sum())  # weighted mean
                row[f"all_{c}"] = float(att[c].mean())
            rows.append(row)
        print(f"seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "weights.csv", index=False)
    cols = ["ess", "top1", "top3", "top1_disagree", "median_disagree", "windows"]
    for c in att.columns:
        df[f"d_{c}"] = df[f"w_{c}"] - df[f"all_{c}"]
    summary = df.groupby("case", sort=False)[
        cols + [f"d_{c}" for c in att.columns]
    ].median()
    pd.set_option("display.width", 220)
    print(summary.round(3).to_string())
    print("\nplain means over all stays (median over seeds):")
    print(df[[f"all_{c}" for c in att.columns]].median().round(3).to_string())


if __name__ == "__main__":
    main()
