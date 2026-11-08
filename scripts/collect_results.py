"""Gather every run's manifest and metrics into outputs/<mode>/results.csv.
Usage: python scripts/collect_results.py --data demo"""

from __future__ import annotations

import argparse

from sepsis_mpc import manifest, paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["demo", "full"], required=True)
    args = p.parse_args()

    df = manifest.collect_results(args.data)
    out = paths.outputs_dir(args.data) / manifest.RESULTS_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[results] {len(df)} runs -> {out}")


if __name__ == "__main__":
    main()
