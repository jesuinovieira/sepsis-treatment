"""Build the shared hourly files: observations (states) and dose signals (actions).
Usage: python scripts/03_build_hourly.py --data demo"""
from __future__ import annotations

import argparse

from sepsis_mpc import config
from sepsis_mpc.data import actions, cohort, states


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["demo", "full"], required=True)
    args = p.parse_args()

    cfg = config.load_data_config(args.data)   # refuses credentialed mode inside an AI session
    coh = cohort.read_cohort(args.data)

    st = states.build_states(args.data, coh, cfg)
    out = states.write_states(args.data, st)
    n_obs = len([c for c in st.columns if c not in states.KEY_COLUMNS + [states.IN_TRAJECTORY]])
    print(f"[03] states: {int(st[states.IN_TRAJECTORY].sum())} stay-hours, {st['stay_id'].nunique()} stays, "
          f"{n_obs} observation columns -> {out}")

    ac = actions.build_actions(args.data, st, cfg)
    out = actions.write_actions(args.data, ac)
    signals = actions.signal_columns(cfg)
    positive = ", ".join(f"{c}>0 in {(ac[c] > 0).mean():.0%}" for c in signals)
    print(f"[03] actions: {len(signals)} signals ({positive}) -> {out}")


if __name__ == "__main__":
    main()
