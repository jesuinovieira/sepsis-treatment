"""Q2 checks: what FQE sees of wrong timing (figure 2), and a truth-free timing signal
(figure 9).

A. FQE refitted for FQI trained on previous states, and for its twin trained on
   overlapping states, both scored on previous states (the twin's own FQE). On the
   rows where the two policies choose differently: how much FQE's value of the twin's
   action differs from that of the previous-state policy's action, Q(s, a_twin) -
   Q(s, a_prev), under each policy's own FQE. A small difference means FQE thinks the
   choice barely matters, although the true gap over the stay is large.
B. Lagged agreement, computable without the truth: how often the policy's action in a
   window equals the clinician's in that window, in the previous one, and in the next.
   A policy that learned from states holding the response may echo the clinician's
   past action (or anticipate the next) more than a previous-state policy does.

Run: uv run python scripts/sim/q2_checks/timing.py [n_seeds_for_A]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sepsis.evaluation import harness, ope

sys.path.insert(0, str(Path(__file__).parent))
from dr import fqe_fit  # noqa: E402

from sepsis import paths  # noqa: E402

OUT = paths.OUTPUTS_ROOT / "sim" / "q2_checks"  # the CSVs, next to the runs
OUT.mkdir(parents=True, exist_ok=True)

RUNS = sorted(harness.RUNS_DIR.glob("*-ope-full-*"))
PAIRS = {
    h: (f"FQI {h} h bins, align=before", f"FQI {h} h bins, align=same")
    for h in (1, 2, 4)
}
OTHERS = {
    "FQI 4h no constraint": "FQI 4 h bins, align=before, no support constraint",
    "CQL 4h": "CQL 4 h bins, align=before",
    "BC 4h": "BC 4 h bins, align=before",
}


def lag_agree(t: ope.Table) -> dict[str, float]:
    n, k = t.n, t.A.size // t.n
    pi, A = t.pi.reshape(k, n), t.A.reshape(k, n)  # window-major
    return {
        "agree": float((pi == A).mean()),
        "agree_prev": float(
            (pi[1:] == A[:-1]).mean()
        ),  # policy at k vs clinician at k-1
        "agree_next": float(
            (pi[:-1] == A[1:]).mean()
        ),  # policy at k vs clinician at k+1
    }


def main() -> None:
    n_a = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    a_rows, b_rows = [], []
    res_all = {}
    for i, folder in enumerate(RUNS):
        cfg = yaml.safe_load((folder / "config.yaml").read_text())
        res = [json.loads(x) for x in
               (folder / "results.jsonl").read_text(encoding="utf-8").splitlines() if x]  # fmt: skip
        seed = res[0]["seed"]
        res_all[seed] = {r["policy"]: r for r in res}
        data = harness.load_data(seed, cfg["data"])
        for h, (prev, over) in PAIRS.items():
            tp = ope.load_answers(folder, data, prev, "before")
            to = ope.load_answers(folder, data, over, "before")
            for label, t, pol in ((f"FQI {h}h previous", tp, prev),
                                  (f"FQI {h}h overlapping", to, over)):  # fmt: skip
                b_rows.append({"seed": seed, "policy": label,
                               "err": (res_all[seed][pol].get("fqe_before") or
                                       res_all[seed][pol]["fqe"]) - res_all[seed][pol]["mortality"],
                               **lag_agree(t)})  # fmt: skip
            if h == 4 and i < n_a:
                diff = tp.pi != to.pi
                for label, t in (("previous", tp), ("overlapping", to)):
                    _, reg = fqe_fit(t, seed)
                    q_prev = reg.predict(ope._inputs(t.S, tp.pi, t.coder))
                    q_over = reg.predict(ope._inputs(t.S, to.pi, t.coder))
                    q_all = np.column_stack([
                        reg.predict(ope._inputs(t.S, np.full(t.A.size, a), t.coder))
                        for a in range(t.coder.n_actions)
                    ])  # fmt: skip
                    a_rows.append({
                        "seed": seed, "fqe_of": label, "share_differ": diff.mean(),
                        "q_over_minus_prev": float((q_over - q_prev)[diff].mean()),
                        "q_spread_actions": float((q_all.max(1) - q_all.min(1)).mean()),
                        "true_gap": res_all[seed][over]["mortality"]
                        - res_all[seed][prev]["mortality"],
                    })  # fmt: skip
        for label, pol in OTHERS.items():
            t = ope.load_answers(folder, data, pol, "before")
            r = res_all[seed][pol]
            b_rows.append({"seed": seed, "policy": label,
                           "err": r["fqe"] - r["mortality"], **lag_agree(t)})  # fmt: skip
        print(f"seed {seed} done", flush=True)
    pd.set_option("display.width", 200)
    a = pd.DataFrame(a_rows)
    a.to_csv(OUT / "timing_a.csv", index=False)
    print("A. FQE at 4 h, rows where the two policies differ (median over seeds):")
    print(a.groupby("fqe_of")[["share_differ", "q_over_minus_prev", "q_spread_actions",
                               "true_gap"]].median().round(3).to_string())  # fmt: skip
    b = pd.DataFrame(b_rows)
    b.to_csv(OUT / "timing_b.csv", index=False)
    b["echo"] = b["agree_prev"] - b["agree"]
    b["anticipate"] = b["agree_next"] - b["agree"]
    print("\nB. lagged agreement (median over seeds):")
    print(b.groupby("policy")[["agree", "agree_prev", "agree_next", "echo", "anticipate",
                               "err"]].median().round(3).to_string())  # fmt: skip


if __name__ == "__main__":
    main()
