"""Q2 check: does a doubly robust estimate beat WIS and FQE?

Weighted doubly robust (per-decision, Thomas & Brunskill 2016) on the previous-state
table: FQE's values as the baseline, the normalised importance weights at each decision
to correct it. FQE is refitted from the saved answers exactly as the run fitted it (the
refit must reproduce the run's `fqe` / `fqe_before` column), then its last regression
gives Q(s, a) and V(s) = Q(s, policy). Weights: soft 0.99 for deterministic policies, the
policy's own probabilities for the clinician copy; clinician probabilities cross-fitted.
Not cross-fitted between FQE and the correction (a cheap first test).

    V = sum_t sum_i [ w_it r_it - (w_it Q(s_it, a_it) - w_i,t-1 V(s_it)) ]

with w_it the stay's cumulative ratio up to decision t, normalised over stays, and
w_i,-1 = 1/n. The reward is the stay's mortality at its last decision.

Run: uv run python scripts/sim/q2_checks/dr.py [n_seeds]
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import yaml

from sepsis import paths  # noqa: E402
from sepsis.evaluation import harness, ope

OUT = paths.OUTPUTS_ROOT / "sim" / "q2_checks"  # the CSVs, next to the runs
OUT.mkdir(parents=True, exist_ok=True)

RUNS = sorted(harness.RUNS_DIR.glob("*-ope-full-*"))
POLICIES = {  # label -> (policy, run column of its FQE on previous states)
    "FQI 4h previous": ("FQI 4 h bins, align=before", "fqe"),
    "FQI 4h no constraint": (
        "FQI 4 h bins, align=before, no support constraint",
        "fqe",
    ),
    "FQI 4h overlapping": ("FQI 4 h bins, align=same", "fqe_before"),
    "CQL 4h": ("CQL 4 h bins, align=before", "fqe"),
    "BC 4h": ("BC 4 h bins, align=before", "fqe"),
    "clinician copy 4h": ("BC 4 h bins, align=before, sampled", "fqe"),
}


def fqe_fit(t: ope.Table, seed: int):
    """`ope.fqe`, returning the last regression as well."""
    r = np.where(t.done, t.mortality[t.patient], 0.0)
    horizon = int(t.done.size / max(t.done.sum(), 1))
    X = ope._inputs(t.S, t.A, t.coder)
    first = np.zeros(t.patient.size, bool)
    first[: t.n] = True
    P = None if t.P is None else t.P[first]
    target, value, sweeps, reg = r.copy(), np.nan, 0, None
    while sweeps < ope.FQE_MAX_SWEEPS * horizon:
        reg = ope.FQE_MODELS["trees"](seed + sweeps).fit(X, target)
        target = r + np.where(
            t.done, 0.0, ope._q_policy(reg, t.S2, t.pi2, t.P2, t.coder)
        )
        before = value
        value = float(ope._q_policy(reg, t.S[first], t.pi[first], P, t.coder).mean())
        sweeps += 1
        if sweeps >= horizon and abs(value - before) < ope.FQE_TOL:
            break
    return value, reg


def wdr(t: ope.Table, reg, P_b: np.ndarray, soften: float = 0.99) -> float:
    n, k = t.n, t.A.size // t.n
    pi_prob = t.prob_of(t.A)
    if t.P is None:
        pi_prob = np.where(t.pi == t.A, soften, (1 - soften) / (t.coder.n_actions - 1))
    ratio = (pi_prob / P_b[np.arange(t.A.size), t.A]).reshape(k, n)  # window-major
    r = np.where(t.done, t.mortality[t.patient], 0.0).reshape(k, n)
    q = reg.predict(ope._inputs(t.S, t.A, t.coder)).reshape(k, n)
    v = ope._q_policy(reg, t.S, t.pi, t.P, t.coder).reshape(k, n)
    logw = np.cumsum(np.log(ratio), axis=0)
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)  # normalised over stays, per decision
    w_prev = np.vstack([np.full((1, n), 1.0 / n), w[:-1]])
    return float((w * r - (w * q - w_prev * v)).sum())


def main() -> None:
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else len(RUNS)
    rows = []
    for folder in RUNS[:n_seeds]:
        cfg = yaml.safe_load((folder / "config.yaml").read_text())
        res = [
            json.loads(x)
            for x in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if x
        ]
        seed = res[0]["seed"]
        by = {x["policy"]: x for x in res}
        data = harness.load_data(seed, cfg["data"])
        P_b = None
        for label, (pol, col) in POLICIES.items():
            t = ope.load_answers(folder, data, pol, "before")
            if P_b is None:
                P_b = ope.behaviour_prob(t.S, t.A, t.patient, t.coder.n_actions, seed)
            value, reg = fqe_fit(t, seed)
            soft = by[pol].get("wis_soft") if col == "fqe" else None
            rows.append(
                {
                    "seed": seed,
                    "policy": label,
                    "truth": by[pol]["mortality"],
                    "fqe": value,
                    "fqe_run": by[pol][col],
                    "dr": wdr(t, reg, P_b),
                    "wis_soft": soft,
                }
            )
        print(f"seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dr.csv", index=False)
    print("largest |refit - run| FQE:", float((df["fqe"] - df["fqe_run"]).abs().max()))
    pd.set_option("display.width", 200)
    for est in ("fqe", "dr", "wis_soft"):
        df[f"err_{est}"] = df[est] - df["truth"]
    g = df.groupby("policy", sort=False)
    out = pd.DataFrame(
        {
            "truth": g["truth"].median(),
            **{f"{e} error": g[f"err_{e}"].median() for e in ("fqe", "dr", "wis_soft")},
            **{
                f"{e} rmse": g[f"err_{e}"].apply(lambda x: np.sqrt((x**2).mean()))
                for e in ("fqe", "dr", "wis_soft")
            },
        }
    )
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
