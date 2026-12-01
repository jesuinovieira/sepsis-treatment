"""Write the tuning sweep's configs (one per job) next to this file.

    uv run python configs/sim/tune/make.py

Tuning seeds 100-102, never the reported 0-19. Corrected tables only (align=before).
Learners and the MPC planner are tuned per window (1, 2, 4 h); what does not depend
on the clock (the fitted patient, TFM's network) is tuned once, at 1 h. Each grid
holds the current defaults, so "keep the default" is always a candidate.
"""

from itertools import product
from pathlib import Path

import yaml

HERE = Path(__file__).parent
DATA = {
    "train": 3000,
    "ope": 1000,
    "test": 1000,
    "clinician_eps": 0.2,
    "episode_hours": 48,
    "follow_up_hours": 120,
}
MPC = ["sepsis.policies.mpc", "sepsis.policies.mpc.tfm"]


def write(name: str, policies: list[dict], plugins: list[str] | None = None) -> None:
    cfg = {
        "data": DATA,
        "seeds": [100],
        "plugins": plugins or [],
        "policies": policies,
        "estimators": [],
    }
    (HERE / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


for hours in (1, 2, 4):
    base = {"hours": hours, "align": "before"}
    # FQI: the support constraint and the regression trees' leaf size
    write(
        f"fqi_{hours}h",
        [
            {"policy": "fqi", **base, "support": s, "leaf": leaf}
            for s, leaf in product((0.1, 0.3, 0.5, None), (5, 10, 20))
        ],
    )
    # CQL: the conservative weight and training length, then lr and width once each
    write(
        f"cql_{hours}h",
        [
            {"policy": "cql", **base, "alpha": a, "steps": n}
            for a, n in product((0.1, 0.3, 1.0, 3.0), (10_000, 20_000, 50_000))
        ]
        + [
            {"policy": "cql", **base, "alpha": 1.0, "steps": 20_000, "lr": 1e-3},
            {"policy": "cql", **base, "alpha": 1.0, "steps": 20_000, "hidden": 256},
        ],
    )
    # MPC planner, on the true model: gradient steps, step size and polish sweeps
    write(
        f"oracle_{hours}h",
        [
            {"policy": "mpc_oracle", "hours": hours, "steps": n, "lr": lr}
            for n, lr in product((150, 300, 600), (0.1, 0.3, 1.0))
        ]
        + [{"policy": "mpc_oracle", "hours": hours, "sweeps": s} for s in (1, 6)],
        MPC,
    )

# Fitted patient (window-independent): fit steps and step size, 3 jobs of 3
fits = list(product((30, 60, 120), (0.02, 0.05, 0.1)))
for i in range(3):
    write(
        f"fit_{i}",
        [
            {"policy": "mpc_fit", "hours": 1, "fit_steps": n, "fit_lr": lr}
            for n, lr in fits[3 * i : 3 * i + 3]
        ],
        MPC,
    )

# Capped TFM (window-independent network): width x learning rate, a job per width
for state, width in product(("chart", "full"), (128, 256, 512)):
    write(
        f"tfm_{state}_w{width}",
        [
            {
                "policy": "mpc_tfm",
                "state": state,
                "support": True,
                "hours": 1,
                "width": width,
                "model_lr": lr,
            }
            for lr in (3e-4, 1e-3, 3e-3)
        ],
        MPC,
    )
