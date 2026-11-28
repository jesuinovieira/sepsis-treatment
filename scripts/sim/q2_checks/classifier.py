"""Q2 check: is the single-fit clinician classifier overconfident (figure 6)?

The single fit is trained on the held-out stays it then scores; cross-fitting scores
each stay with trees that never saw it. On the 4 h previous-state table:
A. the probability each classifier gives the action the clinician actually took, on all
   rows and on rows the cross-fit calls rare (< 0.05); overconfidence = inflated there.
B. who carries the WIS weight under each classifier (soft 0.99; the clinician copy uses
   its own probabilities): weighted mean of the stay's share of rare actions, its
   outcome and antibiotic timing, against the plain mean.

Run: uv run python scripts/sim/q2_checks/classifier.py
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
LOW = 0.05
POLICIES = {
    "FQI 4h": "FQI 4 h bins, align=before",
    "CQL 4h": "CQL 4 h bins, align=before",
    "BC 4h": "BC 4 h bins, align=before",
    "clinician copy 4h": "BC 4 h bins, align=before, sampled",
}


def stay_weights(t: ope.Table, P_b: np.ndarray, soften: float) -> np.ndarray:
    pi_prob = t.prob_of(t.A)
    if t.P is None:
        pi_prob = np.where(t.pi == t.A, soften, (1 - soften) / (t.coder.n_actions - 1))
    with np.errstate(divide="ignore"):
        lr = np.log(pi_prob) - np.log(P_b[np.arange(t.A.size), t.A])
    lw = np.zeros(t.n)
    np.add.at(lw, t.patient, lr)
    w = np.exp(lw - lw[np.isfinite(lw)].max())
    return w / w.sum()


def main() -> None:
    a_rows, b_rows = [], []
    for folder in RUNS:
        cfg = yaml.safe_load((folder / "config.yaml").read_text())
        first = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()[0]
        seed = json.loads(first)["seed"]
        data = harness.load_data(seed, cfg["data"])
        t0 = ope.load_answers(folder, data, POLICIES["FQI 4h"], "before")
        args = (t0.S, t0.A, t0.patient, t0.coder.n_actions, seed)
        P = {
            "cross-fitted": ope.behaviour_prob(*args),
            "single fit": ope.behaviour_prob(*args, cross_fit=False),
        }
        idx = np.arange(t0.A.size)
        rare = P["cross-fitted"][idx, t0.A] < LOW
        for name, Pb in P.items():
            p = Pb[idx, t0.A]
            a_rows.append(
                {"seed": seed, "classifier": name, "p_all": p.mean(),
                 "p_rare": p[rare].mean(), "share_rare": rare.mean(),
                 "loglik": np.log(p).mean()}
            )  # fmt: skip
        rare_share = np.zeros(t0.n)
        np.add.at(rare_share, t0.patient, rare.astype(float))
        rare_share /= t0.A.size // t0.n
        att = {
            "rare_share": rare_share,
            "mortality": model.mortality(data.ope_logs.final_damage),
            "t_abx": data.ope_patients["theta"]["t_abx"],
        }
        for label, pol in POLICIES.items():
            t = ope.load_answers(folder, data, pol, "before")
            for name, Pb in P.items():
                w = stay_weights(t, Pb, 0.99)
                row = {"seed": seed, "policy": label, "classifier": name,
                       "ess": 1 / (w**2).sum()}  # fmt: skip
                for k, v in att.items():
                    row[f"d_{k}"] = float((w * v).sum() - v.mean())
                b_rows.append(row)
        print(f"seed {seed} done", flush=True)
    pd.set_option("display.width", 200)
    a = pd.DataFrame(a_rows)
    print("A. probability of the clinician's own action (median over seeds):")
    print(a.groupby("classifier")[["p_all", "p_rare", "share_rare", "loglik"]].median()
          .round(3).to_string())  # fmt: skip
    b = pd.DataFrame(b_rows)
    b.to_csv(OUT / "classifier.csv", index=False)
    print("\nB. weighted minus plain mean (median over seeds):")
    print(b.groupby(["policy", "classifier"])[
        ["ess", "d_rare_share", "d_mortality", "d_t_abx"]].median().round(3).to_string()
    )  # fmt: skip


if __name__ == "__main__":
    main()
