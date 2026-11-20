"""Summarise harness runs: mortality per policy across seeds, paired differences, and
the standard figures.

    uv run python scripts/sim/02_report.py                       # every run
    uv run python scripts/sim/02_report.py --runs 2026-11-17-sweep-*
    uv run python scripts/sim/02_report.py --reference "clinician (as logged)" --estimate wis

Figures go to outputs/sim/figures/ (or --out).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sepsis import paths
from sepsis.evaluation import results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--runs",
        help="a run folder, or a pattern under outputs/sim/runs/ (default: all)",
    )
    p.add_argument("--metric", default="mortality")
    p.add_argument("--reference", help="policy to subtract, seed by seed")
    p.add_argument("--estimate", help="an estimate column to plot against the truth")
    p.add_argument("--out", type=Path, default=paths.OUTPUTS_ROOT / "sim" / "figures")
    args = p.parse_args()

    df = results.load(args.runs)
    fmt = lambda x: f"{x:.3f}"  # noqa: E731
    print(f"{args.metric} across seeds (mean, 95% interval half-width)")
    print(results.summary(df, args.metric).to_string(float_format=fmt))
    if args.reference:
        print(f"\nminus {args.reference!r}, seed by seed")
        print(
            results.paired(df, args.reference, args.metric).to_string(float_format=fmt)
        )

    args.out.mkdir(parents=True, exist_ok=True)
    results.plot_policies(df, args.out / f"policies-{args.metric}.png", args.metric)
    if args.estimate:
        results.plot_estimates(
            df, args.estimate, args.out / f"estimate-{args.estimate}.png"
        )
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
