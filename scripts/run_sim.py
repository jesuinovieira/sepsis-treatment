"""Generate logs from the scripted clinician, learn policies from them with fitted Q
iteration on a fixed grid, and score every policy in the simulator, for each seed.

    python scripts/run_sim.py --config baseline
    python scripts/run_sim.py --config sweep --seeds $(seq 0 19)

Writes one row per seed and policy to outputs/sim/<config>/results.json and prints the
mean mortality per policy across seeds. With --save-logs, also the clinician's logs
(the training data) of each seed to outputs/sim/<config>/logs/seed<k>.npz."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from sepsis import paths
from sepsis.evaluation.true_value import score
from sepsis.policies import fqi
from sepsis.sim import binning, model, sim


def run_seed(
    cfg: dict[str, Any], seed: int, logs_dir: Path | None = None, version: str = ""
) -> list[dict[str, Any]]:
    """Score the reference policies and every FQI fit in `cfg`; one row per policy.

    With `logs_dir`, also save the clinician's logs and the patients behind them.
    """
    # Separate random streams for training patients, test patients, scoring and logs.
    # Every policy treats the same test patients. The charting noise is not shared: it
    # comes from the same random stream as the controller's own random choices.
    train = model.sample_patients(cfg["train"], seed=100 + seed)
    test = model.sample_patients(cfg["test"], seed=200 + seed)
    rows: list[dict[str, Any]] = []
    # Decisions in the first episode_hours, then a follow-up before mortality is read
    horizon = {"hours": cfg["episode_hours"], "follow_up": cfg["follow_up_hours"]}

    def add(name: str, controller: sim.Controller, **extra: Any) -> None:
        """Score `controller` on the test patients, print the row and keep it."""
        result = score(controller, test, seed=300 + seed, **horizon)
        row = {"seed": seed, "policy": name, **result}
        row.update(extra)
        print(
            f"seed {seed:3d}  {name:48s} damage {row['damage']:.3f} ± {row['damage_se']:.3f}"
            f"   mortality {row['mortality']:.3f} (window {row['mortality_window']:.3f})"
            f"   fluid {row['fluid_l']:.2f} L"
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
    logs = sim.simulate(train, sim.Clinician(eps=eps), seed=400 + seed, **horizon)
    if logs_dir is not None:
        theta = {f"theta_{k}": v for k, v in train["theta"].items()}
        logs.save(
            logs_dir / f"seed{seed}.npz",
            x0=train["x0"],
            **theta,
            version=np.array(version),
        )
    for c in cfg["fqi"]:
        hours, align, support = c["hours"], c["align"], c["support"]
        gamma = c.get("gamma_per_hour", 1.0)
        window = int(round(hours / model.TICK))
        coder = binning.ActionCoder.fit(logs, window)
        data = binning.transitions(logs, window, align, coder)

        t0 = time.time()
        policy = fqi.fit(data, coder, support=support, gamma_per_hour=gamma, seed=seed)
        label = f"FQI {hours:g} h bins, align={align}"
        label += "" if support else ", no support constraint"
        label += "" if gamma == 1.0 else f", gamma {gamma:g}/h"
        add(
            label,
            sim.GridPolicy(policy, window),
            hours=hours,
            align=align,
            support=support,
            gamma_per_hour=gamma,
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


def _version() -> str:
    """Git commit of the code, with "-dirty" if the simulator code has uncommitted changes."""
    git = ["git", "-C", str(paths.REPO_ROOT)]
    commit = subprocess.run(
        [*git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    )
    dirty = subprocess.run(
        [*git, "status", "--porcelain", "--", "sepsis", "scripts", "configs"],
        capture_output=True,
        text=True,
    )
    return commit.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="baseline", help="a file in configs/sim/")
    p.add_argument("--seeds", type=int, nargs="+", help="override the config's seeds")
    p.add_argument("--train", type=int, help="override: patients in the logs")
    p.add_argument("--test", type=int, help="override: patients used to score")
    p.add_argument("--out", type=Path, help="default: outputs/sim/<config>/")
    p.add_argument("--save-logs", action="store_true", help="save each seed's logs")
    args = p.parse_args()

    cfg = yaml.safe_load(
        (paths.REPO_ROOT / "configs" / "sim" / f"{args.config}.yaml").read_text()
    )
    for key in ("seeds", "train", "test"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)

    version = _version()
    out = args.out or paths.OUTPUTS_ROOT / "sim" / args.config
    logs_dir = out / "logs" if args.save_logs else None
    if logs_dir is not None:
        logs_dir.mkdir(parents=True, exist_ok=True)

    rows = [r for seed in cfg["seeds"] for r in run_seed(cfg, seed, logs_dir, version)]
    summary(rows)

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps({"config": cfg, "version": version, "rows": rows}, indent=1)
    )
    print(f"\n-> {out / 'results.json'}")


if __name__ == "__main__":
    main()
