"""Compute per policy: training time against deciding time per patient-hour.

    uv run python scripts/sim/07_compute.py outputs/sim/runs/2026-12-01-last-*

Reads every results.jsonl under the given run folders. Prints the median over seeds
per policy (with the device it ran on) and writes compute.csv and compute.png to
outputs/sim/figures/ (or --out). What counts as training and deciding: see
`sepsis/evaluation/compute.py`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sepsis import paths
from sepsis.evaluation import compute


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+", type=Path, help="run folders")
    p.add_argument("--out", type=Path, default=paths.OUTPUTS_ROOT / "sim" / "figures")
    args = p.parse_args()

    tab = compute.table(compute.load(args.runs))
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    args.out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(args.out / "compute.csv", index=False)
    compute.plot(tab, args.out / "compute.png")
    print(f"\n-> {args.out / 'compute.png'}")


if __name__ == "__main__":
    main()
