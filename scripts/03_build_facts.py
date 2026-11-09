"""Build the shared facts: every reading and every interval record of the cohort stays.
Usage: python scripts/03_build_facts.py --data demo"""

from __future__ import annotations

import argparse

from sepsis_mpc import config, manifest
from sepsis_mpc.data import cohort, facts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["demo", "full"], required=True)
    args = p.parse_args()

    # refuses credentialed mode inside an AI session
    cfg = config.load_data_config(args.data)
    coh = cohort.read_cohort(args.data)

    rd = facts.build_readings(args.data, coh, cfg)
    out = facts.write_readings(args.data, rd)
    print(
        f"[03] readings: {len(rd)} rows, {rd['feature'].nunique()} features, {rd['stay_id'].nunique()} stays -> {out}"
    )

    iv = facts.build_intervals(args.data, coh, cfg)
    out = facts.write_intervals(args.data, iv)
    print(f"[03] intervals: {len(iv)} rows, {iv['signal'].nunique()} signals -> {out}")

    out, data_hash = manifest.write_data_manifest(args.data, cfg)
    print(f"[03] manifest: data hash {data_hash} -> {out}")


if __name__ == "__main__":
    main()
