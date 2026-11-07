"""Build the shared hourly files: observations and dose signals.
Usage: python scripts/03_build_hourly.py --data demo"""
from __future__ import annotations

import argparse

from sepsis_mpc import config
from sepsis_mpc.data import cohort, doses, observations


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["demo", "full"], required=True)
    args = p.parse_args()

    cfg = config.load_data_config(args.data)   # refuses credentialed mode inside an AI session
    coh = cohort.read_cohort(args.data)

    obs = observations.build_observations(args.data, coh, cfg)
    out = observations.write_observations(args.data, obs)
    n_obs = len([c for c in obs.columns if c not in observations.KEY_COLUMNS + [observations.IN_TRAJECTORY]])
    print(f"[03] observations: {int(obs[observations.IN_TRAJECTORY].sum())} stay-hours, {obs['stay_id'].nunique()} stays, "
          f"{n_obs} observation columns -> {out}")

    dos = doses.build_doses(args.data, obs, cfg)
    out = doses.write_doses(args.data, dos)
    signals = doses.signal_columns(cfg)
    positive = ", ".join(f"{c}>0 in {(dos[c] > 0).mean():.0%}" for c in signals)
    print(f"[03] doses: {len(signals)} signals ({positive}) -> {out}")


if __name__ == "__main__":
    main()
