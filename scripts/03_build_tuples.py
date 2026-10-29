"""Build hourly states, actions, rewards and the tuple file. Usage: python scripts/03_build_tuples.py --data demo"""
from __future__ import annotations

import argparse

from sepsis_mpc import config
from sepsis_mpc.data import cohort, states


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["demo", "full"], required=True)
    args = p.parse_args()

    cfg = config.load_data_config(args.data)   # refuses credentialed mode inside an AI session
    coh = cohort.read_cohort(args.data)

    st = states.build_states(args.data, coh, cfg)
    out = states.write_states(args.data, st)
    n_features = len([c for c in st.columns if c not in states.KEY_COLUMNS and not c.endswith(states.MEASURED_SUFFIX)])
    print(f"[03] states: {len(st)} stay-hours, {st['stay_id'].nunique()} stays, {n_features} features -> {out}")
    raise SystemExit("TODO(step 1): actions, rewards, tuples not implemented yet")


if __name__ == "__main__":
    main()
