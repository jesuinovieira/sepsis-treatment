"""Build one variant's tuple file from the shared hourly files.
Usage: python scripts/04_build_variant.py --data demo --variant default"""
from __future__ import annotations

import argparse

from sepsis_mpc import config
from sepsis_mpc.data import cohort, doses, observations, tuples


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["demo", "full"], required=True)
    p.add_argument("--variant", default="default", help="name of a file in configs/variants/")
    args = p.parse_args()

    cfg = config.load_data_config(args.data)   # refuses credentialed mode inside an AI session
    vcfg = config.load_variant(args.variant)
    coh = cohort.read_cohort(args.data)
    obs = observations.read_observations(args.data)
    dos = doses.read_doses(args.data)

    tp, bins, medians, summary = tuples.build_tuples(coh, obs, dos, cfg, vcfg)
    out = tuples.write_tuples(args.data, vcfg, tp, bins, medians, summary)
    print(f"[04] variant {summary['variant']} ({summary['variant_hash']}): {summary['n_rows']} rows, "
          f"{summary['n_stays']} stays, step {summary['decision_step_hours']} h, "
          f"{summary['n_state_columns']} state columns, split {summary['stays_per_split']} -> {out}")


if __name__ == "__main__":
    main()
