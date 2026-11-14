"""Generate logs from the scripted clinician, learn policies from them with fitted Q
iteration on a fixed grid, and score every policy in the simulator, for each seed.

    python scripts/run_sim.py --config baseline
    python scripts/run_sim.py --config sweep --seeds $(seq 0 19)

Writes one row per seed and policy to outputs/sim/<config>/results.json and prints the
mean mortality per policy across seeds."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from sepsis import paths
from sepsis.evaluation.true_value import score
from sepsis.policies import fqi
from sepsis.sim import binning, model, sim


def run_seed(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Score the reference policies and every FQI fit in `cfg`; one row per policy."""
    # Separate random streams for training patients, test patients, scoring and logs.
    # Every policy treats the same test patients. The charting noise is not shared: it
    # comes from the same random stream as the controller's own random choices.
    train = model.sample_patients(cfg["train"], seed=100 + seed)
    test = model.sample_patients(cfg["test"], seed=200 + seed)
    rows: list[dict[str, Any]] = []

    def add(name: str, controller: sim.Controller, **extra: Any) -> None:
        """Score `controller` on the test patients, print the row and keep it."""
        row = {"seed": seed, "policy": name, **score(controller, test, seed=300 + seed)}
        row.update(extra)
        print(
            f"seed {seed:3d}  {name:48s} damage {row['damage']:.3f} ± {row['damage_se']:.3f}"
            f"   mortality {row['mortality']:.3f}   fluid {row['fluid_l']:.2f} L"
            f"   mean vasopressor {row['vaso_mean']:.3f}",
            flush=True,
        )
        rows.append(row)

    # Reference policies
    eps = cfg["clinician_eps"]
    add("no treatment", sim.NoTreatment())
    add("clinician (as logged)", sim.Clinician(eps=eps))
    add("clinician (no random actions)", sim.Clinician(eps=0.0))

    # Learned policies: all fitted on the same logs
    logs = sim.simulate(train, sim.Clinician(eps=eps), seed=400 + seed)
    for c in cfg["fqi"]:
        hours, align, support = c["hours"], c["align"], c["support"]
        window = int(round(hours / model.TICK))
        coder = binning.ActionCoder.fit(logs, window)
        data = binning.transitions(logs, window, align, coder)

        t0 = time.time()
        policy = fqi.fit(data, coder, support=support, seed=seed)
        label = f"FQI {hours:g} h bins, align={align}" + (
            "" if support else ", no support constraint"
        )
        add(
            label,
            sim.GridPolicy(policy, window),
            hours=hours,
            align=align,
            support=support,
            fit_seconds=time.time() - t0,
        )
    return rows


def summary(rows: list[dict[str, Any]]) -> None:
    """Mean mortality per policy across seeds, ± 1.96 standard errors."""
    print("\nmortality across seeds (mean ± 1.96 se)")
    for name in dict.fromkeys(r["policy"] for r in rows):
        m = np.array([r["mortality"] for r in rows if r["policy"] == name])
        half = 1.96 * m.std(ddof=1) / np.sqrt(m.size) if m.size > 1 else float("nan")
        print(f"  {name:48s} {m.mean():.3f} ± {half:.3f}   ({m.size} seeds)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="baseline", help="a file in configs/sim/")
    p.add_argument("--seeds", type=int, nargs="+", help="override the config's seeds")
    p.add_argument("--train", type=int, help="override: patients in the logs")
    p.add_argument("--test", type=int, help="override: patients used to score")
    p.add_argument("--out", type=Path, help="default: outputs/sim/<config>/")
    args = p.parse_args()

    cfg = yaml.safe_load(
        (paths.REPO_ROOT / "configs" / "sim" / f"{args.config}.yaml").read_text()
    )
    for key in ("seeds", "train", "test"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)

    rows = [row for seed in cfg["seeds"] for row in run_seed(cfg, seed)]
    summary(rows)

    out = args.out or paths.OUTPUTS_ROOT / "sim" / args.config
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps({"config": cfg, "rows": rows}, indent=1)
    )
    print(f"\n-> {out / 'results.json'}")


if __name__ == "__main__":
    main()
