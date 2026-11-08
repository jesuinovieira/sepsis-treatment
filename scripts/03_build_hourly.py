"""Build the shared facts and the hourly views of them.
Usage: python scripts/03_build_hourly.py --data demo"""

from __future__ import annotations

import argparse

from sepsis_mpc import config, manifest
from sepsis_mpc.data import cohort, doses, facts, observations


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

    obs = observations.build_observations(coh, rd, iv, cfg)
    out = observations.write_observations(args.data, obs)
    n_obs = len(
        [
            c
            for c in obs.columns
            if c not in observations.KEY_COLUMNS + [observations.IN_TRAJECTORY]
        ]
    )
    print(
        f"[03] observations: {int(obs[observations.IN_TRAJECTORY].sum())} stay-hours, {obs['stay_id'].nunique()} stays, "
        f"{n_obs} observation columns -> {out}"
    )

    dos = doses.build_doses(obs, iv, cfg)
    out = doses.write_doses(args.data, dos)
    signals = doses.signal_columns(cfg)
    positive = ", ".join(f"{c}>0 in {(dos[c] > 0).mean():.0%}" for c in signals)
    print(f"[03] doses: {len(signals)} signals ({positive}) -> {out}")

    out, data_hash = manifest.write_data_manifest(args.data, cfg)
    print(f"[03] manifest: data hash {data_hash} -> {out}")


if __name__ == "__main__":
    main()
