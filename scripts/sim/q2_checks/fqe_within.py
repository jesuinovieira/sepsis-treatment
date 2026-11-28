"""Q2 check: does the clinician's action reveal the pressure inside the window?

The overlapping state of a window summarises its own readings; the previous state is
what was charted before it. If the action predicts the window's own pressure much better
than the previous state alone, the action was chosen on readings the previous state does
not hold (confounding by indication), and FQE's Q(state, action) mixes the action's
effect with the course that made the clinician pick it.

Run: uv run python scripts/sim/q2_checks/fqe_within.py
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
from sepsis.evaluation import harness, ope
from sepsis.sim import binning

OUT = paths.OUTPUTS_ROOT / "sim" / "q2_checks"  # the CSVs, next to the runs
OUT.mkdir(parents=True, exist_ok=True)

RUNS = sorted(harness.RUNS_DIR.glob("*-ope-full-*"))
TARGETS = ("map_mean", "map_last", "lactate")


def cv_r2(X, y, groups, seed) -> float:
    pred = np.zeros(y.size)
    for fit, held in GroupKFold(5).split(X, y, groups):
        reg = ExtraTreesRegressor(
            n_estimators=100, min_samples_leaf=50, n_jobs=-1, random_state=seed
        ).fit(X[fit], y[fit])
        pred[held] = reg.predict(X[held])
    return r2_score(y, pred)


def main() -> None:
    rows = []
    for folder in RUNS[:5]:
        cfg = yaml.safe_load((folder / "config.yaml").read_text())
        first = (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()[0]
        seed = json.loads(first)["seed"]
        data = harness.load_data(seed, cfg["data"])
        for hours in (1, 4):
            prev = ope.bin_logs(data.ope_logs, hours * 12, "before")
            over = ope.bin_logs(data.ope_logs, hours * 12, "same")
            assert np.array_equal(prev.A, over.A) and np.array_equal(
                prev.patient, over.patient
            )
            fl, va = prev.coder.decode(prev.A)
            X_sa = np.column_stack([prev.S, fl, va])
            for name in TARGETS:
                y = over.S[:, binning.FEATURES.index(name)]
                ok = np.isfinite(y)
                r_s = cv_r2(prev.S[ok], y[ok], prev.patient[ok], seed)
                r_sa = cv_r2(X_sa[ok], y[ok], prev.patient[ok], seed)
                rows.append(
                    {"seed": seed, "hours": hours, "target": name,
                     "r2_state": r_s, "r2_state_action": r_sa, "gain": r_sa - r_s}
                )  # fmt: skip
        print(f"seed {seed} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fqe_within.csv", index=False)
    print(
        df.groupby(["hours", "target"])[["r2_state", "r2_state_action", "gain"]]
        .median()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
