"""Build one variant's tuple file from the facts.
Usage: python scripts/mimic/04_build_variant.py --data demo --variant default

Future work: on hold since 2026-11-17, no result uses its output (docs/mimic.md)."""

from __future__ import annotations

import argparse

from sepsis import config, manifest
from sepsis.data import cohort, facts
from sepsis.mdp import tuples


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["demo", "full"], required=True)
    p.add_argument(
        "--variant", default="default", help="name of a file in configs/variants/"
    )
    args = p.parse_args()

    # refuses credentialed mode inside an AI session
    cfg = config.load_data_config(args.data)
    vcfg = config.load_variant(args.variant)
    coh = cohort.read_cohort(args.data)
    rd = facts.read_readings(args.data)
    iv = facts.read_intervals(args.data)

    build = tuples.build_tuples(coh, rd, iv, cfg, vcfg)
    out = tuples.write_tuples(args.data, vcfg, build)
    summary = build.summary
    print(
        f"[04] variant {summary['variant']} ({summary['variant_hash']}): {summary['n_rows']} rows, "
        f"{summary['n_stays']} stays, step {summary['step']}, "
        f"{summary['n_state_columns']} state columns, split {summary['stays_per_split']} -> {out}"
    )
    out = manifest.write_variant_manifest(args.data, vcfg)
    print(f"[04] manifest -> {out}")


if __name__ == "__main__":
    main()
