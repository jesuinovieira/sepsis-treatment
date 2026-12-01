"""Q2 figures: off-policy estimates against the truth, one question per figure.

    uv run python scripts/sim/04_ope_figures.py --runs "*-last-ope-eps20-*"

Figures, `accuracy.csv` (per panel: points with a value, mean error, RMSE, rank
correlation) and `6-selection.csv` (each estimator's pick per seed) go to
outputs/sim/figures/q2/ (or --out). What goes in each figure: configs/sim/ope_figures.yaml.
`--runs` takes the runs of one clinician randomness; figure 11 compares the levels and
names its own run sets in the config (`randomness`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sepsis import paths
from sepsis.evaluation import harness, ope_figures


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--runs",
        default="*-last-ope-eps20-*",
        help="run folders under outputs/sim/runs/",
    )
    p.add_argument("--config", default="ope_figures")
    p.add_argument(
        "--out", type=Path, default=paths.OUTPUTS_ROOT / "sim" / "figures" / "q2"
    )
    args = p.parse_args()

    cfg = harness.load_config(args.config)
    df = ope_figures.load(args.runs)
    levels = sorted(df["clinician_eps"].unique())
    if len(levels) > 1:  # figures 1-10 describe one level; figure 11 compares them
        raise SystemExit(f"--runs mixes clinician randomness levels {levels}")
    print(f"{df['seed'].nunique()} seeds, {df['policy'].nunique()} policies")
    b = cfg["best"]
    best = ope_figures.best_per_class(
        df, cfg["classes"], b["criterion"], b.get("prefer")
    )
    print("best per class:", best)
    acc = ope_figures.make_all(df, cfg, args.out)
    print(acc.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if "randomness" in cfg:  # figure 11, from its own run sets
        table = ope_figures.make_randomness(cfg, args.out)
        if table is not None:
            print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
